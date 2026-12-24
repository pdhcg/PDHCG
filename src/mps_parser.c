/*
Copyright 2025 Haihao Lu
Copyright 2026 Hongpei Li

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

        http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

#include "mps_parser.h"
#include "parse_number.h"
#include "pdhcg.h"
#include "utils.h"
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zlib.h>

#define READER_BUFFER_SIZE (4 * 1024 * 1024)

/* Open-addressing map from names to dense indices in insertion order. Each
   slot keeps a name's hash and its offset in one contiguous buffer, so a
   lookup usually reads one slot and one name instead of following a chain
   of separately allocated nodes. */
typedef struct
{
    uint32_t hash;
    int index; /* -1 marks an empty slot */
    size_t name_offset;
} NameSlot;

typedef struct
{
    NameSlot *slots;
    size_t capacity; /* power of two, at least twice size */
    size_t size;
    char *names;
    size_t names_used;
    size_t names_capacity;
} NameMap;

static uint32_t hash_name(const char *name)
{
    uint64_t hash = UINT64_C(1469598103934665603);
    for (const unsigned char *p = (const unsigned char *)name; *p; ++p)
        hash = (hash ^ *p) * UINT64_C(1099511628211);
    /* FNV-1a mixes the low bits poorly; finish with a MurmurHash3 step. */
    hash ^= hash >> 33;
    hash *= UINT64_C(0xff51afd7ed558ccd);
    hash ^= hash >> 33;
    return (uint32_t)hash;
}

static NameSlot *namemap_allocate_slots(size_t capacity)
{
    NameSlot *slots = safe_malloc(capacity * sizeof(NameSlot));
    for (size_t i = 0; i < capacity; ++i)
        slots[i].index = -1;
    return slots;
}

static void namemap_init(NameMap *map, size_t capacity)
{
    memset(map, 0, sizeof(NameMap));
    map->capacity = 16;
    while (map->capacity < capacity)
        map->capacity *= 2;
    map->slots = namemap_allocate_slots(map->capacity);
}

static void namemap_resize(NameMap *map)
{
    size_t capacity = map->capacity * 2;
    NameSlot *slots = namemap_allocate_slots(capacity);
    for (size_t i = 0; i < map->capacity; ++i)
    {
        if (map->slots[i].index < 0)
            continue;
        size_t j = map->slots[i].hash & (capacity - 1);
        while (slots[j].index >= 0)
            j = (j + 1) & (capacity - 1);
        slots[j] = map->slots[i];
    }
    free(map->slots);
    map->slots = slots;
    map->capacity = capacity;
}

static void namemap_free(NameMap *map)
{
    if (!map)
        return;
    free(map->slots);
    free(map->names);
    memset(map, 0, sizeof(NameMap));
}

/* Return the slot holding name, or the empty slot where it belongs. */
static size_t namemap_find(const NameMap *map, const char *name, uint32_t hash)
{
    size_t mask = map->capacity - 1;
    size_t i = hash & mask;
    while (map->slots[i].index >= 0 &&
           (map->slots[i].hash != hash || strcmp(map->names + map->slots[i].name_offset, name) != 0))
        i = (i + 1) & mask;
    return i;
}

static int namemap_get(const NameMap *map, const char *name)
{
    return map->slots[namemap_find(map, name, hash_name(name))].index;
}

static int namemap_put(NameMap *map, const char *name)
{
    if (2 * (map->size + 1) > map->capacity)
        namemap_resize(map);

    uint32_t hash = hash_name(name);
    size_t i = namemap_find(map, name, hash);
    if (map->slots[i].index >= 0)
        return map->slots[i].index;

    size_t length = strlen(name) + 1;
    if (map->names_used + length > map->names_capacity)
    {
        size_t capacity = map->names_capacity ? map->names_capacity : 4096;
        while (map->names_used + length > capacity)
            capacity *= 2;
        map->names = safe_realloc(map->names, capacity);
        map->names_capacity = capacity;
    }
    memcpy(map->names + map->names_used, name, length);
    map->slots[i].hash = hash;
    map->slots[i].index = (int)map->size++;
    map->slots[i].name_offset = map->names_used;
    map->names_used += length;
    return map->slots[i].index;
}

/* Messages of one reading attempt; only the attempt whose result is used prints them. */
typedef struct
{
    char *text;
    size_t length;
    size_t capacity;
} MpsLog;

static void mps_log(MpsLog *log, const char *format, ...)
{
    va_list args;
    va_start(args, format);
    va_list measure;
    va_copy(measure, args);
    int needed = vsnprintf(NULL, 0, format, measure);
    va_end(measure);
    if (needed > 0)
    {
        if (log->length + (size_t)needed + 1 > log->capacity)
        {
            size_t capacity = log->capacity == 0 ? 256 : log->capacity;
            while (log->length + (size_t)needed + 1 > capacity)
                capacity *= 2;
            log->text = safe_realloc(log->text, capacity);
            log->capacity = capacity;
        }
        vsnprintf(log->text + log->length, (size_t)needed + 1, format, args);
        log->length += (size_t)needed;
    }
    va_end(args);
}

typedef struct
{
    bool is_gz;
    union FileHandle
    {
        gzFile gz_f;
        FILE *f;
    } handle;

    char *buffer;
    char *current_pos;
    char *end_pos;
    bool line_too_long;
} FastLineReader;

static FastLineReader *fast_reader_open(const char *filename)
{
    FastLineReader *reader = safe_calloc(1, sizeof(FastLineReader));

    reader->buffer = safe_malloc(READER_BUFFER_SIZE);

    if (strlen(filename) > 3 && strcmp(filename + strlen(filename) - 3, ".gz") == 0)
    {
        reader->is_gz = true;
        reader->handle.gz_f = gzopen(filename, "rb");
        if (!reader->handle.gz_f)
        {
            free(reader->buffer);
            free(reader);
            return NULL;
        }
        /* A larger zlib buffer helps when reading large .mps.gz files. */
        (void)gzbuffer(reader->handle.gz_f, 128 * 1024);
    }
    else
    {
        reader->is_gz = false;
        reader->handle.f = fopen(filename, "r");
        if (!reader->handle.f)
        {
            free(reader->buffer);
            free(reader);
            return NULL;
        }
    }

    reader->current_pos = reader->buffer;
    reader->end_pos = reader->buffer;

    return reader;
}

static void fast_reader_close(FastLineReader *reader)
{
    if (!reader)
        return;
    if (reader->is_gz)
    {
        if (reader->handle.gz_f)
            gzclose(reader->handle.gz_f);
    }
    else
    {
        if (reader->handle.f)
            fclose(reader->handle.f);
    }
    free(reader->buffer);
    free(reader);
}

static char *fast_reader_gets(FastLineReader *reader, char *line_buf, int line_buf_size)
{
    int len = 0;

    while (1)
    {

        if (reader->current_pos >= reader->end_pos)
        {
            if (reader->is_gz)
            {
                int bytes_read = gzread(reader->handle.gz_f, reader->buffer, READER_BUFFER_SIZE);
                if (bytes_read <= 0)
                {

                    return (len > 0) ? line_buf : NULL;
                }
                reader->end_pos = reader->buffer + bytes_read;
            }
            else
            {
                size_t bytes_read = fread(reader->buffer, 1, READER_BUFFER_SIZE, reader->handle.f);
                if (bytes_read <= 0)
                {
                    return (len > 0) ? line_buf : NULL;
                }
                reader->end_pos = reader->buffer + bytes_read;
            }
            reader->current_pos = reader->buffer;
        }

        char *newline_pos = (char *)memchr(reader->current_pos, '\n', reader->end_pos - reader->current_pos);

        int bytes_to_copy;
        bool line_complete = (newline_pos != NULL);

        if (line_complete)
        {
            bytes_to_copy = newline_pos - reader->current_pos + 1;
        }
        else
        {
            bytes_to_copy = reader->end_pos - reader->current_pos;
        }

        if (len + bytes_to_copy >= line_buf_size)
        {
            reader->line_too_long = true;
            return NULL;
        }

        memcpy(line_buf + len, reader->current_pos, bytes_to_copy);
        len += bytes_to_copy;
        reader->current_pos += bytes_to_copy;
        line_buf[len] = '\0';

        if (line_complete)
        {
            return line_buf;
        }
    }
}

typedef struct
{
    int *row_indices;
    int *col_indices;
    double *values;
    size_t nnz;
    size_t capacity;
} CooMatrix;

typedef struct
{
    char *name;
    char type;
} BufferedRow;

/* QCMATRIX entries of every constraint row, tagged with their constraint. */
typedef struct
{
    int *constraint;
    int *rows;
    int *cols;
    double *values;
    size_t nnz;
    size_t capacity;
} QcEntries;

/* Free format is read strictly first. A fixed-format file with spaces in its names splits into the
   wrong fields, which shows up as a field count, number or name that no free-format line has; such a
   mismatch stops the strict reading, and the file is read again by column positions. If that fails
   too, the lenient free reading of earlier versions decides, so no file that read before fails now. */
typedef enum
{
    MPS_FREE_STRICT,
    MPS_FIXED,
    MPS_FREE_LENIENT
} MpsReadMode;

typedef struct
{

    gzFile gz_file;
    FILE *file;
    bool is_gzipped;

    MpsReadMode mode;
    bool format_mismatch;
    MpsLog *log;

    NameMap row_map;
    NameMap col_map;
    /* N rows after the objective; lines may refer to them, and they are ignored. */
    NameMap free_rows;

    CooMatrix coo_matrix;
    CooMatrix coo_matrix_q;
    BufferedRow *buffered_rows;
    size_t num_buffered_rows;
    size_t buffered_rows_capacity;

    char *constraint_types;
    double *objective_coeffs;
    double *var_lower_bounds;
    double *var_upper_bounds;
    unsigned char *col_binary_default;
    unsigned char *col_has_lower_bound;
    double *constraint_lower_bounds;
    double *constraint_upper_bounds;

    size_t col_capacity;
    size_t constraint_capacity;

    char *objective_row_name;
    char *current_col_name;
    int current_col_idx;
    double objective_constant;
    bool is_maximize;
    bool in_integer_block;
    int error_flag;

    QcEntries qc_entries;
    /* Constraint row of each quadratic constraint, in order of first QCMATRIX. */
    int *qc_rows;
    size_t num_qcs;
    size_t qc_rows_capacity;
    /* Row -> quadratic constraint index + 1; zero means no QCMATRIX seen yet. */
    int *qc_by_row;
    int qc_current;
    bool qc_current_is_obj;

} MpsParserState;

static int add_coo_entry(CooMatrix *coo, int row, int col, double value)
{
    if (coo->nnz >= coo->capacity)
    {
        size_t new_capacity = (coo->capacity == 0) ? 8 : coo->capacity * 2;
        coo->row_indices = (int *)safe_realloc(coo->row_indices, new_capacity * sizeof(int));
        coo->col_indices = (int *)safe_realloc(coo->col_indices, new_capacity * sizeof(int));
        coo->values = (double *)safe_realloc(coo->values, new_capacity * sizeof(double));
        coo->capacity = new_capacity;
    }
    coo->row_indices[coo->nnz] = row;
    coo->col_indices[coo->nnz] = col;
    coo->values[coo->nnz] = value;
    coo->nnz++;
    return 0;
}

static void add_qc_entry(QcEntries *entries, int constraint, int row, int col, double value)
{
    if (entries->nnz >= entries->capacity)
    {
        size_t new_capacity = (entries->capacity == 0) ? 1024 : entries->capacity * 2;
        entries->constraint = (int *)safe_realloc(entries->constraint, new_capacity * sizeof(int));
        entries->rows = (int *)safe_realloc(entries->rows, new_capacity * sizeof(int));
        entries->cols = (int *)safe_realloc(entries->cols, new_capacity * sizeof(int));
        entries->values = (double *)safe_realloc(entries->values, new_capacity * sizeof(double));
        entries->capacity = new_capacity;
    }
    entries->constraint[entries->nnz] = constraint;
    entries->rows[entries->nnz] = row;
    entries->cols[entries->nnz] = col;
    entries->values[entries->nnz] = value;
    entries->nnz++;
}

static bool ensure_column_capacity(MpsParserState *state)
{
    if (state->col_map.size < state->col_capacity)
    {
        return true;
    }

    size_t new_cap = (state->col_capacity == 0) ? 256 : state->col_capacity * 2;

    if (new_cap < state->col_capacity)
    {
        return false;
    }

    state->objective_coeffs = (double *)safe_realloc(state->objective_coeffs, new_cap * sizeof(double));
    state->var_lower_bounds = (double *)safe_realloc(state->var_lower_bounds, new_cap * sizeof(double));
    state->var_upper_bounds = (double *)safe_realloc(state->var_upper_bounds, new_cap * sizeof(double));
    state->col_binary_default =
        (unsigned char *)safe_realloc(state->col_binary_default, new_cap * sizeof(unsigned char));
    state->col_has_lower_bound =
        (unsigned char *)safe_realloc(state->col_has_lower_bound, new_cap * sizeof(unsigned char));

    for (size_t i = state->col_capacity; i < new_cap; ++i)
    {
        state->objective_coeffs[i] = 0.0;
        state->var_lower_bounds[i] = 0.0;
        state->var_upper_bounds[i] = INFINITY;
        state->col_binary_default[i] = 0;
        state->col_has_lower_bound[i] = 0;
    }

    state->col_capacity = new_cap;
    return true;
}

typedef enum
{
    SEC_NONE,
    SEC_ROWS,
    SEC_COLUMNS,
    SEC_RHS,
    SEC_RANGES,
    SEC_BOUNDS,
    SEC_OBJSENSE,
    SEC_SOS,
    SEC_UNSUPPORTED,
    SEC_ENDATA,
    SEC_QUADOBJ,
    SEC_QMATRIX,
    SEC_QCMATRIX
} MpsSection;

/* Records a line that the current mode cannot read; returns whether reading stops. */
static bool format_mismatch(MpsParserState *state)
{
    if (state->mode == MPS_FREE_LENIENT)
        return false;
    state->format_mismatch = true;
    return true;
}

static int read_value(MpsParserState *state, const char *token, double *value)
{
    char *end = NULL;
    *value = pdhcg_parse_double(token, &end);
    if ((end == token || *end != '\0') && format_mismatch(state))
        return -1;
    return 0;
}

static bool is_number(const char *token)
{
    char *end = NULL;
    pdhcg_parse_double(token, &end);
    return end != token && *end == '\0';
}

/* Adds a column first named in BOUNDS or a quadratic section. Returns its index, or -1. */
static int add_late_column(MpsParserState *state, const char *name)
{
    if (!ensure_column_capacity(state))
        return -1;
    return namemap_put(&state->col_map, name);
}

static bool is_objective_row(const MpsParserState *state, const char *name)
{
    return state->objective_row_name && strcmp(name, state->objective_row_name) == 0;
}

/* A row name that is neither a constraint nor the objective must be a free row. */
static int check_unknown_row(MpsParserState *state, const char *name)
{
    if (namemap_get(&state->free_rows, name) == -1 && format_mismatch(state))
        return -1;
    return 0;
}

static bool section_has_fixed_fields(MpsSection section)
{
    return section == SEC_ROWS || section == SEC_COLUMNS || section == SEC_RHS || section == SEC_RANGES ||
        section == SEC_BOUNDS || section == SEC_QUADOBJ || section == SEC_QMATRIX || section == SEC_QCMATRIX;
}

/* Fixed-format fields, zero-based: 1 = [1, 3), 2 = [4, 12), 3 = [14, 22), 4 = [24, 36), 5 = [39, 47)
   and 6 = [49, 61). Names may contain spaces, so the columns between name fields must be blank.
   Numbers that run past their field, as some writers produce, are kept whole: up to field 5, or to
   the end of the line where a section has no field 5. Returns the number of tokens in the order the
   free-format handlers expect, or -1 if the line does not fit the layout. */
static int split_fixed_fields(const char *line, MpsSection section, char *buffer, char *tokens[6])
{
    static const size_t field_begin[6] = {1, 4, 14, 24, 39, 49};
    static const size_t blank_columns[] = {0, 3, 12, 13, 22, 23, 47, 48};
    bool has_field_five = section == SEC_COLUMNS || section == SEC_RHS || section == SEC_RANGES;
    const size_t field_end[6] = {3, 12, 22, has_field_five ? 39 : SIZE_MAX, 47, SIZE_MAX};
    size_t num_blank_columns = has_field_five ? 8 : 6;

    size_t length = strcspn(line, "\r\n");
    if (memchr(line, '\t', length))
        return -1;
    for (size_t i = 0; i < num_blank_columns; ++i)
    {
        if (blank_columns[i] < length && line[blank_columns[i]] != ' ')
            return -1;
    }

    char *fields[6];
    char *out = buffer;
    for (int f = 0; f < 6; ++f)
    {
        size_t lo = field_begin[f] < length ? field_begin[f] : length;
        size_t hi = field_end[f] < length ? field_end[f] : length;
        if (!has_field_five && f > 3)
            lo = hi = length;
        while (lo < hi && line[lo] == ' ')
            lo++;
        while (hi > lo && line[hi - 1] == ' ')
            hi--;
        memcpy(out, line + lo, hi - lo);
        out[hi - lo] = '\0';
        fields[f] = out;
        out += hi - lo + 1;
    }

    int n = 0;
    switch (section)
    {
        case SEC_ROWS:
            tokens[n++] = fields[0];
            tokens[n++] = fields[1];
            break;
        case SEC_COLUMNS:
            /* Writers put 'MARKER' in field 3 or 4 and its keyword in a later field. */
            for (int f = 2; f < 4 && n == 0; ++f)
            {
                if (strcmp(fields[f], "'MARKER'") != 0)
                    continue;
                tokens[n++] = fields[1];
                tokens[n++] = fields[f];
                for (int g = f + 1; g < 6 && n == 2; ++g)
                {
                    if (fields[g][0] != '\0')
                        tokens[n++] = fields[g];
                }
            }
            if (n > 0)
                break;
            /* A blank name continues the previous column, as an even count does in free format. */
            for (int f = fields[1][0] == '\0' ? 2 : 1; f < 6; ++f)
                tokens[n++] = fields[f];
            break;
        case SEC_RHS:
        case SEC_RANGES:
            for (int f = 1; f < 6; ++f)
                tokens[n++] = fields[f];
            break;
        case SEC_BOUNDS:
            for (int f = 0; f < 4; ++f)
                tokens[n++] = fields[f];
            break;
        default:
            for (int f = 1; f < 4; ++f)
                tokens[n++] = fields[f];
            break;
    }
    while (n > 0 && tokens[n - 1][0] == '\0')
        n--;
    return n;
}

static void free_parser_state(MpsParserState *state);
static int finalize_rows(MpsParserState *state);
static int parse_rows_section(MpsParserState *state, char **tokens, int n_tokens);
static int parse_columns_section(MpsParserState *state, char **tokens, int n_tokens);
static int add_column_entries(MpsParserState *state, int col_idx, char **tokens, int pair_start_index, int n_tokens);
static int parse_rhs_section(MpsParserState *state, char **tokens, int n_tokens);
static int parse_ranges_section(MpsParserState *state, char **tokens, int n_tokens);
static int parse_bounds_section(MpsParserState *state, char **tokens, int n_tokens);
static int parse_quadobj_section(MpsParserState *state, char **tokens, int n_tokens, bool fill_sym);
static int open_qcmatrix_row(MpsParserState *state, const char *row_name);
static int parse_qcmatrix_section(MpsParserState *state, char **tokens, int n_tokens);
static int coo_to_csr_component(CsrComponent *csr, CooMatrix *coo, size_t num_constraints);
static int build_quadratic_constraints(qp_problem_t *prob, const MpsParserState *state);

static bool standalone_section_from_name(const char *name, MpsSection *section)
{
    static const char *const unsupported_sections[] = {
        "CSECTION",
        "INDICATORS",
        "DELAYEDROWS",
        "MODELCUTS",
        "USERCUTS",
        "GENCONS",
        "PWLOBJ",
        "PWLNAM",
        "PWLCON",
    };

    static const struct
    {
        const char *name;
        MpsSection section;
    } supported_sections[] = {
        {"ROWS", SEC_ROWS},
        {"COLUMNS", SEC_COLUMNS},
        {"RHS", SEC_RHS},
        {"RANGES", SEC_RANGES},
        {"BOUNDS", SEC_BOUNDS},
        {"OBJSENSE", SEC_OBJSENSE},
        {"OBJSENS", SEC_OBJSENSE},
        {"SOS", SEC_SOS},
        {"SETS", SEC_SOS},
        {"QUADOBJ", SEC_QUADOBJ},
        {"QSECTION", SEC_QUADOBJ},
        {"QMATRIX", SEC_QMATRIX},
        {"ENDATA", SEC_ENDATA},
    };

    for (size_t i = 0; i < sizeof(supported_sections) / sizeof(supported_sections[0]); ++i)
    {
        if (strcmp(name, supported_sections[i].name) == 0)
        {
            *section = supported_sections[i].section;
            return true;
        }
    }
    for (size_t i = 0; i < sizeof(unsupported_sections) / sizeof(unsupported_sections[0]); ++i)
    {
        if (strcmp(name, unsupported_sections[i]) == 0)
        {
            *section = SEC_UNSUPPORTED;
            return true;
        }
    }
    return false;
}

static qp_problem_t *read_mps_with_mode(const char *filename, MpsReadMode mode, MpsLog *log, bool *mismatch)
{
    MpsParserState state = {0};
    state.qc_current = -1;
    state.mode = mode;
    state.log = log;
    MpsSection current_section = SEC_NONE;
    bool rows_finalized = false;

    FastLineReader *reader = fast_reader_open(filename);
    if (!reader)
    {
        mps_log(log, "ERROR: Could not open file %s\n", filename);
        return NULL;
    }

    namemap_init(&state.row_map, 1024);
    namemap_init(&state.col_map, 1024);
    namemap_init(&state.free_rows, 16);

    char line[4096];
    char field_buffer[sizeof(line) + 8];
    while (!state.error_flag)
    {
        if (!fast_reader_gets(reader, line, sizeof(line)))
        {
            if (reader->line_too_long)
            {
                mps_log(log, "ERROR: Line too long to fit in buffer.\n");
                state.error_flag = 1;
            }
            break;
        }

        if (line[0] == '*' || line[0] == '\n' || line[0] == '\r')
            continue;

        char *tokens[6] = {NULL};
        int n_tokens = 0;
        /* Fixed-format section headers start in column 1 and are split like free format. */
        bool fixed_fields =
            mode == MPS_FIXED && (line[0] == ' ' || line[0] == '\t') && section_has_fixed_fields(current_section);
        if (fixed_fields)
        {
            n_tokens = split_fixed_fields(line, current_section, field_buffer, tokens);
            if (n_tokens < 0)
            {
                format_mismatch(&state);
                state.error_flag = 1;
                break;
            }
        }
        else
        {
            if (mode == MPS_FIXED)
                memcpy(field_buffer, line, strlen(line) + 1);

            /* Split in place like strtok_r, which is slow enough to show up in large files. */
            char *cursor = line;
            while (n_tokens < 6)
            {
                while (*cursor == ' ' || *cursor == '\t' || *cursor == '\n' || *cursor == '\r')
                    cursor++;
                if (*cursor == '\0')
                    break;
                tokens[n_tokens++] = cursor;
                while (*cursor != '\0' && *cursor != ' ' && *cursor != '\t' && *cursor != '\n' && *cursor != '\r')
                    cursor++;
                if (*cursor == '\0')
                    break;
                *cursor++ = '\0';
            }
        }
        if (n_tokens == 0)
            continue;

        if (!fixed_fields)
        {
            bool inline_objsense =
                n_tokens == 2 && (strcmp(tokens[0], "OBJSENSE") == 0 || strcmp(tokens[0], "OBJSENS") == 0);
            MpsSection next_section = SEC_NONE;
            /* An unsupported header may carry more words. Headers start in column 1. */
            bool standalone_section = (n_tokens == 1 || tokens[0] == line) &&
                standalone_section_from_name(tokens[0], &next_section) &&
                (n_tokens == 1 || next_section == SEC_UNSUPPORTED);
            if (standalone_section || inline_objsense)
            {
                if (inline_objsense)
                    next_section = SEC_OBJSENSE;

                if (next_section == SEC_UNSUPPORTED)
                {
                    mps_log(log, "ERROR: Unsupported MPS section '%s'.\n", tokens[0]);
                    state.error_flag = 1;
                    break;
                }

                if (current_section == SEC_ROWS && next_section != SEC_ROWS && !rows_finalized)
                {
                    if (finalize_rows(&state) != 0)
                        state.error_flag = 1;
                    rows_finalized = true;
                }

                current_section = next_section;
                if (current_section == SEC_ENDATA)
                    break;
                if (inline_objsense)
                    state.is_maximize = strcmp(tokens[1], "MAX") == 0 || strcmp(tokens[1], "MAXIMIZE") == 0;
                continue;
            }

            bool objective_section = strcmp(tokens[0], "QSECTION") == 0;
            if ((objective_section || strcmp(tokens[0], "QCMATRIX") == 0) &&
                (n_tokens == 2 || (mode == MPS_FIXED && n_tokens > 2)))
            {
                const char *row_name = tokens[1];
                if (mode == MPS_FIXED)
                {
                    /* A fixed-format row name may contain spaces: take the rest of the line. */
                    char *name = strstr(field_buffer, tokens[0]) + strlen(tokens[0]);
                    while (*name == ' ' || *name == '\t')
                        name++;
                    name[strcspn(name, "\r\n")] = '\0';
                    for (size_t end = strlen(name); end > 0 && (name[end - 1] == ' ' || name[end - 1] == '\t');)
                        name[--end] = '\0';
                    row_name = name;
                }
                if (current_section == SEC_ROWS && !rows_finalized)
                {
                    if (finalize_rows(&state) != 0)
                        state.error_flag = 1;
                    rows_finalized = true;
                }
                current_section = objective_section ? SEC_QUADOBJ : SEC_QCMATRIX;
                if (objective_section && !is_objective_row(&state, row_name))
                {
                    mps_log(log, "ERROR: QSECTION is supported for the objective only, not for '%s'.\n", row_name);
                    state.error_flag = 1;
                }
                else if (!objective_section && open_qcmatrix_row(&state, row_name) != 0)
                    state.error_flag = 1;
                continue;
            }

            /* No free-format data line has six fields; a name with a space adds one. */
            if (mode == MPS_FREE_STRICT && n_tokens == 6 && section_has_fixed_fields(current_section) &&
                format_mismatch(&state))
            {
                state.error_flag = 1;
                break;
            }
        }

        switch (current_section)
        {
            case SEC_OBJSENSE:
                if (n_tokens > 0 && (strcmp(tokens[0], "MAX") == 0 || strcmp(tokens[0], "MAXIMIZE") == 0))
                {
                    state.is_maximize = true;
                }
                break;
            case SEC_ROWS:
                if (parse_rows_section(&state, tokens, n_tokens) != 0)
                    state.error_flag = 1;
                break;
            case SEC_COLUMNS:
                if (parse_columns_section(&state, tokens, n_tokens) != 0)
                    state.error_flag = 1;
                break;
            case SEC_RHS:
                if (parse_rhs_section(&state, tokens, n_tokens) != 0)
                    state.error_flag = 1;
                break;
            case SEC_RANGES:
                if (parse_ranges_section(&state, tokens, n_tokens) != 0)
                    state.error_flag = 1;
                break;
            case SEC_BOUNDS:
                if (parse_bounds_section(&state, tokens, n_tokens) != 0)
                    state.error_flag = 1;
                break;
            case SEC_QUADOBJ:
                if (parse_quadobj_section(&state, tokens, n_tokens, true) != 0)
                    state.error_flag = 1;
                break;
            case SEC_QMATRIX:
                if (parse_quadobj_section(&state, tokens, n_tokens, false) != 0)
                    state.error_flag = 1;
                break;
            case SEC_QCMATRIX:
                if (parse_qcmatrix_section(&state, tokens, n_tokens) != 0)
                    state.error_flag = 1;
                break;
            case SEC_SOS:
                break;
            default:
                break;
        }
    }

    fast_reader_close(reader);

    if (!state.error_flag && !rows_finalized && state.num_buffered_rows > 0)
    {
        if (finalize_rows(&state) != 0)
            state.error_flag = 1;
        rows_finalized = true;
    }

    if (state.error_flag)
    {
        mps_log(log, "ERROR: Failed to parse MPS file.\n");
        *mismatch = state.format_mismatch;
        free_parser_state(&state);
        return NULL;
    }

    for (size_t col = 0; col < state.col_map.size; ++col)
    {
        if (state.col_binary_default[col])
        {
            state.var_lower_bounds[col] = 0.0;
            state.var_upper_bounds[col] = 1.0;
        }
    }

    qp_problem_t *prob = safe_calloc(1, sizeof(qp_problem_t));

    prob->num_variables = state.col_map.size;
    prob->num_constraints = state.row_map.size;
    prob->affine_cone_offset =
        prob->num_constraints > 0 ? (double *)safe_calloc((size_t)prob->num_constraints, sizeof(double)) : NULL;
    prob->constraint_matrix_num_nonzeros = state.coo_matrix.nnz;
    prob->objective_sparse_matrix_num_nonzeros = state.coo_matrix_q.nnz;
    prob->num_rank_lowrank_obj = 0;
    prob->objective_lowrank_matrix_num_nonzeros = 0;
    prob->objective_lowrank_matrix = NULL;
    prob->objective_constant = state.is_maximize ? -state.objective_constant : state.objective_constant;

    prob->objective_vector = state.objective_coeffs;
    prob->variable_lower_bound = state.var_lower_bounds;
    prob->variable_upper_bound = state.var_upper_bounds;
    prob->constraint_lower_bound = state.constraint_lower_bounds;
    prob->constraint_upper_bound = state.constraint_upper_bounds;

    prob->primal_start = NULL;
    prob->dual_start = NULL;

    state.objective_coeffs = NULL;
    state.var_lower_bounds = NULL;
    state.var_upper_bounds = NULL;
    state.constraint_lower_bounds = NULL;
    state.constraint_upper_bounds = NULL;

    if (state.is_maximize)
    {
        for (int i = 0; i < prob->num_variables; ++i)
        {
            prob->objective_vector[i] *= -1.0;
        }
        for (int i = 0; i < prob->objective_sparse_matrix_num_nonzeros; ++i)
        {
            state.coo_matrix_q.values[i] *= -1.0;
        }
    }

    prob->constraint_matrix = (CsrComponent *)safe_malloc(sizeof(CsrComponent));

    prob->constraint_matrix->row_ptr = NULL;
    prob->constraint_matrix->col_ind = NULL;
    prob->constraint_matrix->val = NULL;

    if (coo_to_csr_component(prob->constraint_matrix, &state.coo_matrix, prob->num_constraints) != 0)
    {
        mps_log(log, "ERROR: Failed to convert COO Constraint matrix to CSR format.\n");
        qp_problem_free(prob);
        free_parser_state(&state);
        return NULL;
    }

    prob->objective_sparse_matrix = (CsrComponent *)safe_malloc(sizeof(CsrComponent));

    prob->objective_sparse_matrix->row_ptr = NULL;
    prob->objective_sparse_matrix->col_ind = NULL;
    prob->objective_sparse_matrix->val = NULL;

    if (coo_to_csr_component(prob->objective_sparse_matrix, &state.coo_matrix_q, prob->num_variables) != 0)
    {
        mps_log(log, "ERROR: Failed to convert COO Objective matrix to CSR format.\n");
        qp_problem_free(prob);
        free_parser_state(&state);
        return NULL;
    }
    prob->objective_lowrank_matrix = (CsrComponent *)safe_malloc(sizeof(CsrComponent));

    prob->objective_lowrank_matrix->row_ptr = (int *)safe_calloc(1, sizeof(int));
    ;
    prob->objective_lowrank_matrix->col_ind = NULL;
    prob->objective_lowrank_matrix->val = NULL;

    if (build_quadratic_constraints(prob, &state) != 0)
    {
        qp_problem_free(prob);
        free_parser_state(&state);
        return NULL;
    }

    free_parser_state(&state);
    return prob;
}

qp_problem_t *read_mps_file(const char *filename)
{
    static const MpsReadMode modes[] = {MPS_FREE_STRICT, MPS_FIXED, MPS_FREE_LENIENT};
    for (size_t i = 0; i < sizeof(modes) / sizeof(modes[0]); ++i)
    {
        MpsLog log = {0};
        bool mismatch = false;
        qp_problem_t *prob = read_mps_with_mode(filename, modes[i], &log, &mismatch);
        /* Strict free reading fails for good on anything but a format mismatch. */
        bool final = prob || (modes[i] == MPS_FREE_STRICT && !mismatch) || modes[i] == MPS_FREE_LENIENT;
        if (final && log.text)
            fputs(log.text, stderr);
        free(log.text);
        if (final)
            return prob;
    }
    return NULL;
}

static int parse_rows_section(MpsParserState *state, char **tokens, int n_tokens)
{
    char type = n_tokens > 0 ? tokens[0][0] : '\0';
    if (n_tokens != 2 || (type != 'N' && type != 'E' && type != 'L' && type != 'G') || tokens[0][1] != '\0')
    {
        if (format_mismatch(state))
            return -1;
    }
    if (n_tokens < 2)
        return 0;

    if (state->num_buffered_rows >= state->buffered_rows_capacity)
    {
        state->buffered_rows_capacity = (state->buffered_rows_capacity == 0) ? 64 : state->buffered_rows_capacity * 2;
        state->buffered_rows =
            (BufferedRow *)safe_realloc(state->buffered_rows, state->buffered_rows_capacity * sizeof(BufferedRow));
    }

    BufferedRow *new_row = &state->buffered_rows[state->num_buffered_rows];
    new_row->type = tokens[0][0];
    new_row->name = strdup(tokens[1]);
    if (!new_row->name)
        return -1;

    state->num_buffered_rows++;
    return 0;
}

static int finalize_rows(MpsParserState *state)
{
    int obj_idx = -1;

    for (size_t i = 0; i < state->num_buffered_rows; ++i)
    {
        if (state->buffered_rows[i].type == 'N')
        {
            obj_idx = (int)i;
            break;
        }
    }

    if (obj_idx == -1 && state->num_buffered_rows > 0)
        mps_log(state->log, "Warning: MPS file has no objective row; using a zero objective.\n");

    if (obj_idx != -1)
    {
        state->objective_row_name = strdup(state->buffered_rows[obj_idx].name);
        if (!state->objective_row_name)
            return -1;
    }

    for (size_t i = 0; i < state->num_buffered_rows; ++i)
    {
        if ((int)i == obj_idx)
            continue;

        char type = state->buffered_rows[i].type;
        if (type == 'N')
            namemap_put(&state->free_rows, state->buffered_rows[i].name);
        if (type == 'E' || type == 'L' || type == 'G')
        {
            size_t current_size = state->row_map.size;
            if (current_size >= state->constraint_capacity)
            {
                state->constraint_capacity = (state->constraint_capacity == 0) ? 64 : state->constraint_capacity * 2;
                state->constraint_types =
                    (char *)safe_realloc(state->constraint_types, state->constraint_capacity * sizeof(char));
            }
            namemap_put(&state->row_map, state->buffered_rows[i].name);
            state->constraint_types[current_size] = type;
        }
    }
    size_t num_constraints = state->row_map.size;
    if (num_constraints > 0)
    {
        state->constraint_lower_bounds = safe_malloc(num_constraints * sizeof(double));
        state->constraint_upper_bounds = safe_malloc(num_constraints * sizeof(double));

        for (size_t i = 0; i < num_constraints; ++i)
        {
            char type = state->constraint_types[i];
            if (type == 'L')
            {
                state->constraint_lower_bounds[i] = -INFINITY;
                state->constraint_upper_bounds[i] = 0.0;
            }
            else if (type == 'G')
            {
                state->constraint_lower_bounds[i] = 0.0;
                state->constraint_upper_bounds[i] = INFINITY;
            }
            else // 'E'
            {
                state->constraint_lower_bounds[i] = 0.0;
                state->constraint_upper_bounds[i] = 0.0;
            }
        }
    }
    return 0;
}

static int parse_columns_section(MpsParserState *state, char **tokens, int n_tokens)
{
    if (n_tokens < 2)
        return format_mismatch(state) ? -1 : 0;

    if (n_tokens >= 2 && (strcmp(tokens[1], "'MARKER'") == 0 || strcmp(tokens[1], "MARKER") == 0))
    {
        if (n_tokens >= 3)
        {
            if (strcmp(tokens[2], "'INTORG'") == 0 || strcmp(tokens[2], "INTORG") == 0)
                state->in_integer_block = true;
            else if (strcmp(tokens[2], "'INTEND'") == 0 || strcmp(tokens[2], "INTEND") == 0)
                state->in_integer_block = false;
        }
        free(state->current_col_name);
        state->current_col_name = NULL;
        return 0;
    }

    const char *col_name = NULL;
    int pair_start_index;

    /* Each line of a column repeats its name; reuse the index from the previous line. */
    if (n_tokens % 2 != 0 && state->current_col_name && strcmp(tokens[0], state->current_col_name) == 0)
        return add_column_entries(state, state->current_col_idx, tokens, 1, n_tokens);

    if (n_tokens % 2 != 0)
    {
        free(state->current_col_name);
        state->current_col_name = strdup(tokens[0]);
        if (!state->current_col_name)
            return -1;

        col_name = state->current_col_name;
        pair_start_index = 1;
    }
    else
    {
        if (!state->current_col_name)
        {
            if (!format_mismatch(state))
                mps_log(state->log, "ERROR: Column data found before any column name was defined.\n");
            return -1;
        }
        col_name = state->current_col_name;
        pair_start_index = 0;
    }

    if (!ensure_column_capacity(state))
        return -1;

    size_t old_num_columns = state->col_map.size;
    int col_idx = namemap_put(&state->col_map, col_name);
    if (col_idx == -1)
        return -1;
    if (state->col_map.size > old_num_columns && state->in_integer_block)
        state->col_binary_default[col_idx] = 1;
    state->current_col_idx = col_idx;
    return add_column_entries(state, col_idx, tokens, pair_start_index, n_tokens);
}

static int add_column_entries(MpsParserState *state, int col_idx, char **tokens, int pair_start_index, int n_tokens)
{
    for (int i = pair_start_index; i + 1 < n_tokens; i += 2)
    {
        const char *row_name = tokens[i];
        double value;
        if (read_value(state, tokens[i + 1], &value) != 0)
            return -1;

        if (is_objective_row(state, row_name))
        {
            state->objective_coeffs[col_idx] += value;
        }
        else
        {
            int row_idx = namemap_get(&state->row_map, row_name);
            if (row_idx != -1)
            {
                if (add_coo_entry(&state->coo_matrix, row_idx, col_idx, value) != 0)
                {
                    return -1;
                }
            }
            else if (check_unknown_row(state, row_name) != 0)
            {
                return -1;
            }
        }
    }
    return 0;
}
static int parse_quadobj_section(MpsParserState *state, char **tokens, int n_tokens, bool fill_sym)
{
    if (n_tokens != 3 && format_mismatch(state))
        return -1;
    if (n_tokens < 3)
        return 0;

    const char *row_name1 = tokens[0];
    const char *row_name2 = tokens[1];
    double value;
    if (read_value(state, tokens[2], &value) != 0)
        return -1;

    if (value == 0.0)
        return 0;

    int col_idx1 = namemap_get(&state->col_map, row_name1);
    int col_idx2 = namemap_get(&state->col_map, row_name2);
    if ((col_idx1 == -1 || col_idx2 == -1) && (n_tokens != 3 || !is_number(tokens[2])))
    {
        if (format_mismatch(state))
            return -1;
        mps_log(state->log,
                "Warning: Variable '%s' or '%s' not found in COLUMNS. Skipping "
                "Q-entry.\n",
                row_name1,
                row_name2);
        return 0;
    }
    if (col_idx1 == -1 && (col_idx1 = add_late_column(state, row_name1)) == -1)
        return -1;
    if (col_idx2 == -1 && (col_idx2 = add_late_column(state, row_name2)) == -1)
        return -1;

    if (col_idx1 == col_idx2)
    {
        if (add_coo_entry(&state->coo_matrix_q, col_idx1, col_idx1, value) != 0)
        {
            return -1;
        }
    }
    else
    {
        if (add_coo_entry(&state->coo_matrix_q, col_idx1, col_idx2, value) != 0)
        {
            return -1;
        }
        if (fill_sym)
        {
            if (add_coo_entry(&state->coo_matrix_q, col_idx2, col_idx1, value) != 0)
            {
                return -1;
            }
        }
    }
    return 0;
}

static int open_qcmatrix_row(MpsParserState *state, const char *row_name)
{
    state->qc_current = -1;
    state->qc_current_is_obj = false;

    if (state->objective_row_name && strcmp(row_name, state->objective_row_name) == 0)
    {
        state->qc_current_is_obj = true;
        return 0;
    }

    int row_idx = namemap_get(&state->row_map, row_name);
    if (row_idx == -1)
    {
        if (check_unknown_row(state, row_name) != 0)
            return -1;
        mps_log(state->log, "Warning: QCMATRIX references unknown row '%s'. Skipping.\n", row_name);
        return 0;
    }

    if (!state->qc_by_row)
        state->qc_by_row = (int *)safe_calloc(state->row_map.size, sizeof(int));
    int existing = state->qc_by_row[row_idx];
    if (existing != 0)
    {
        state->qc_current = existing - 1;
        return 0;
    }

    if (state->num_qcs >= state->qc_rows_capacity)
    {
        state->qc_rows_capacity = state->qc_rows_capacity == 0 ? 16 : state->qc_rows_capacity * 2;
        state->qc_rows = (int *)safe_realloc(state->qc_rows, state->qc_rows_capacity * sizeof(int));
    }
    state->qc_rows[state->num_qcs] = row_idx;
    state->qc_current = (int)state->num_qcs;
    state->qc_by_row[row_idx] = state->qc_current + 1;
    state->num_qcs++;
    return 0;
}

static int parse_qcmatrix_section(MpsParserState *state, char **tokens, int n_tokens)
{
    if (n_tokens != 3 && format_mismatch(state))
        return -1;
    if (n_tokens < 3)
        return 0;
    if (state->qc_current < 0 && !state->qc_current_is_obj)
        return 0;

    const char *col_name1 = tokens[0];
    const char *col_name2 = tokens[1];
    double value;
    if (read_value(state, tokens[2], &value) != 0)
        return -1;
    if (value == 0.0)
        return 0;

    int col_idx1 = namemap_get(&state->col_map, col_name1);
    int col_idx2 = namemap_get(&state->col_map, col_name2);
    if ((col_idx1 == -1 || col_idx2 == -1) && (n_tokens != 3 || !is_number(tokens[2])))
    {
        if (format_mismatch(state))
            return -1;
        mps_log(state->log,
                "Warning: QCMATRIX references unknown variable '%s' or '%s'. "
                "Skipping entry.\n",
                col_name1,
                col_name2);
        return 0;
    }
    if (col_idx1 == -1 && (col_idx1 = add_late_column(state, col_name1)) == -1)
        return -1;
    if (col_idx2 == -1 && (col_idx2 = add_late_column(state, col_name2)) == -1)
        return -1;

    if (state->qc_current_is_obj)
        return add_coo_entry(&state->coo_matrix_q, col_idx1, col_idx2, value);
    add_qc_entry(&state->qc_entries, state->qc_current, col_idx1, col_idx2, value);
    return 0;
}

static int parse_rhs_section(MpsParserState *state, char **tokens, int n_tokens)
{
    /* Free format may leave out the set name; fixed format keeps its field, perhaps blank. */
    int start = 1;
    if (state->mode != MPS_FIXED && n_tokens > 0 &&
        (is_objective_row(state, tokens[0]) || namemap_get(&state->row_map, tokens[0]) != -1))
        start = 0;
    if ((n_tokens - start) % 2 != 0 && format_mismatch(state))
        return -1;

    for (int i = start; i + 1 < n_tokens; i += 2)
    {
        const char *row_name = tokens[i];
        double value;
        if (read_value(state, tokens[i + 1], &value) != 0)
            return -1;

        if (is_objective_row(state, row_name))
        {
            state->objective_constant = -value;
        }
        else
        {
            int row_idx = namemap_get(&state->row_map, row_name);
            if (row_idx != -1)
            {
                char type = state->constraint_types[row_idx];
                if (type == 'L')
                    state->constraint_upper_bounds[row_idx] = value;
                else if (type == 'G')
                    state->constraint_lower_bounds[row_idx] = value;
                else
                {
                    state->constraint_lower_bounds[row_idx] = value;
                    state->constraint_upper_bounds[row_idx] = value;
                }
            }
            else if (check_unknown_row(state, row_name) != 0)
            {
                return -1;
            }
        }
    }
    return 0;
}

static int parse_ranges_section(MpsParserState *state, char **tokens, int n_tokens)
{
    int start = state->mode != MPS_FIXED && n_tokens > 0 && namemap_get(&state->row_map, tokens[0]) != -1 ? 0 : 1;
    if ((n_tokens - start) % 2 != 0 && format_mismatch(state))
        return -1;

    for (int i = start; i + 1 < n_tokens; i += 2)
    {
        const char *row_name = tokens[i];
        double range_val;
        if (read_value(state, tokens[i + 1], &range_val) != 0)
            return -1;
        int row_idx = namemap_get(&state->row_map, row_name);

        if (row_idx == -1 && !is_objective_row(state, row_name) && check_unknown_row(state, row_name) != 0)
            return -1;
        if (row_idx != -1)
        {
            char type = state->constraint_types[row_idx];
            double rhs =
                (type == 'L') ? state->constraint_upper_bounds[row_idx] : state->constraint_lower_bounds[row_idx];

            if (type == 'G')
            {
                state->constraint_upper_bounds[row_idx] = rhs + fabs(range_val);
            }
            else if (type == 'L')
            {
                state->constraint_lower_bounds[row_idx] = rhs - fabs(range_val);
            }
            else if (type == 'E')
            {
                if (range_val >= 0)
                {
                    state->constraint_upper_bounds[row_idx] = rhs + range_val;
                }
                else
                {
                    state->constraint_lower_bounds[row_idx] = rhs + range_val;
                }
            }
        }
    }
    return 0;
}

/* Bound types without a value; BV may carry one. */
static bool bound_takes_value(const char *bound_type)
{
    return strcmp(bound_type, "FR") != 0 && strcmp(bound_type, "MI") != 0 && strcmp(bound_type, "PL") != 0 &&
        strcmp(bound_type, "BV") != 0;
}

/* Free format may leave out the set name. */
static int bounds_column_position(const MpsParserState *state, char **tokens, int n_tokens)
{
    if (state->mode == MPS_FIXED)
        return 2;
    if (namemap_get(&state->col_map, tokens[1]) != -1)
        return 1;
    if (n_tokens > 2 && namemap_get(&state->col_map, tokens[2]) != -1)
        return 2;
    return n_tokens == (bound_takes_value(tokens[0]) ? 3 : 2) ? 1 : 2;
}

static bool bounds_line_complete(char **tokens, int n_tokens, int col_pos)
{
    int fields = n_tokens - col_pos;
    if (bound_takes_value(tokens[0]))
        return fields == 2 && is_number(tokens[col_pos + 1]);
    return fields == 1 || (strcmp(tokens[0], "BV") == 0 && fields == 2 && is_number(tokens[col_pos + 1]));
}

static int parse_bounds_section(MpsParserState *state, char **tokens, int n_tokens)
{
    if (n_tokens < 2)
        return format_mismatch(state) ? -1 : 0;

    const char *bound_type = tokens[0];
    int col_pos = bounds_column_position(state, tokens, n_tokens);
    if ((col_pos >= n_tokens || n_tokens > col_pos + 2) && format_mismatch(state))
        return -1;
    if (col_pos >= n_tokens)
        return 0;
    const char *col_name = tokens[col_pos];
    double value = 0.0;
    if (col_pos + 1 < n_tokens && read_value(state, tokens[col_pos + 1], &value) != 0)
        return -1;

    int col_idx = namemap_get(&state->col_map, col_name);
    if (col_idx == -1)
    {
        if (!bounds_line_complete(tokens, n_tokens, col_pos))
            return format_mismatch(state) ? -1 : 0;
        if ((col_idx = add_late_column(state, col_name)) == -1)
            return -1;
    }

    /* Any explicit BOUNDS entry cancels the integer column's implicit [0, 1]. */
    state->col_binary_default[col_idx] = 0;

    if (strcmp(bound_type, "LO") == 0 || strcmp(bound_type, "LI") == 0)
    {
        state->var_lower_bounds[col_idx] = value;
        state->col_has_lower_bound[col_idx] = 1;
    }
    else if (strcmp(bound_type, "UP") == 0 || strcmp(bound_type, "UI") == 0)
    {
        state->var_upper_bounds[col_idx] = value;
        if (value < 0.0 && !state->col_has_lower_bound[col_idx])
            state->var_lower_bounds[col_idx] = -INFINITY;
    }
    else if (strcmp(bound_type, "FX") == 0)
    {
        state->var_lower_bounds[col_idx] = value;
        state->var_upper_bounds[col_idx] = value;
        state->col_has_lower_bound[col_idx] = 1;
    }
    else if (strcmp(bound_type, "FR") == 0)
    {
        state->var_lower_bounds[col_idx] = -INFINITY;
        state->var_upper_bounds[col_idx] = INFINITY;
        state->col_has_lower_bound[col_idx] = 1;
    }
    else if (strcmp(bound_type, "MI") == 0)
    {
        state->var_lower_bounds[col_idx] = -INFINITY;
        state->col_has_lower_bound[col_idx] = 1;
    }
    else if (strcmp(bound_type, "PL") == 0)
    {
        state->var_upper_bounds[col_idx] = INFINITY;
    }
    else if (strcmp(bound_type, "BV") == 0)
    {
        state->var_lower_bounds[col_idx] = 0.0;
        state->var_upper_bounds[col_idx] = 1.0;
        state->col_has_lower_bound[col_idx] = 1;
    }
    return 0;
}

static int coo_to_csr_component(CsrComponent *csr, CooMatrix *coo, size_t num_rows)
{
    csr->row_ptr = (int *)safe_calloc(num_rows + 1, sizeof(int));
    if (!csr->row_ptr)
        return -1;

    if (coo->nnz > 0)
    {
        csr->col_ind = (int *)safe_malloc(coo->nnz * sizeof(int));
        csr->val = (double *)safe_malloc(coo->nnz * sizeof(double));

        if (!csr->col_ind || !csr->val)
            return -1;
        for (size_t i = 0; i < coo->nnz; ++i)
        {
            csr->row_ptr[coo->row_indices[i] + 1]++;
        }
        for (size_t i = 1; i <= num_rows; ++i)
        {
            csr->row_ptr[i] += csr->row_ptr[i - 1];
        }

        int *row_pos = (int *)safe_malloc((num_rows + 1) * sizeof(int));
        memcpy(row_pos, csr->row_ptr, (num_rows + 1) * sizeof(int));

        for (size_t i = 0; i < coo->nnz; ++i)
        {
            int row = coo->row_indices[i];
            int dest_idx = row_pos[row];

            csr->col_ind[dest_idx] = coo->col_indices[i];
            csr->val[dest_idx] = coo->values[i];

            row_pos[row]++;
        }
        free(row_pos);
    }
    else
    {
        csr->col_ind = NULL;
        csr->val = NULL;
    }

    return 0;
}

/* Group QCMATRIX entries by constraint and drop constraints without entries.
   Each constraint's entries are ordered by row, then by file order. */
static int build_quadratic_constraints(qp_problem_t *prob, const MpsParserState *state)
{
    const QcEntries *entries = &state->qc_entries;
    if (entries->nnz == 0)
        return 0;
    if (entries->nnz > INT_MAX)
    {
        mps_log(state->log, "ERROR: QCMATRIX sections have more than %d entries.\n", INT_MAX);
        return -1;
    }
    const int nnz = (int)entries->nnz;
    const int num_qcs = (int)state->num_qcs;
    const int n = prob->num_variables;

    /* Number the constraints that have entries, in order of first QCMATRIX. */
    int *kept_index = (int *)safe_calloc((size_t)num_qcs, sizeof(int));
    for (int k = 0; k < nnz; ++k)
        kept_index[entries->constraint[k]] = 1;
    int kept = 0;
    for (int q = 0; q < num_qcs; ++q)
        kept_index[q] = kept_index[q] ? kept++ : -1;

    int *row_indices = (int *)safe_malloc((size_t)kept * sizeof(int));
    int *offsets = (int *)safe_calloc((size_t)kept + 1, sizeof(int));
    for (int q = 0; q < num_qcs; ++q)
    {
        if (kept_index[q] >= 0)
            row_indices[kept_index[q]] = state->qc_rows[q];
    }
    for (int k = 0; k < nnz; ++k)
        offsets[kept_index[entries->constraint[k]] + 1]++;
    for (int q = 0; q < kept; ++q)
        offsets[q + 1] += offsets[q];

    /* Two stable counting sorts: by row, then by constraint. */
    int *by_row = (int *)safe_malloc((size_t)nnz * sizeof(int));
    int *row_next = (int *)safe_calloc((size_t)n + 1, sizeof(int));
    for (int k = 0; k < nnz; ++k)
        row_next[entries->rows[k] + 1]++;
    for (int row = 0; row < n; ++row)
        row_next[row + 1] += row_next[row];
    for (int k = 0; k < nnz; ++k)
        by_row[row_next[entries->rows[k]]++] = k;
    free(row_next);

    int *next = (int *)safe_malloc((size_t)kept * sizeof(int));
    memcpy(next, offsets, (size_t)kept * sizeof(int));
    int *rows = (int *)safe_malloc((size_t)nnz * sizeof(int));
    int *cols = (int *)safe_malloc((size_t)nnz * sizeof(int));
    double *values = (double *)safe_malloc((size_t)nnz * sizeof(double));
    for (int i = 0; i < nnz; ++i)
    {
        int k = by_row[i];
        int position = next[kept_index[entries->constraint[k]]]++;
        rows[position] = entries->rows[k];
        cols[position] = entries->cols[k];
        values[position] = entries->values[k];
    }
    free(next);
    free(by_row);
    free(kept_index);

    prob->num_quadratic_constraints = kept;
    prob->quadratic_constraint_row_indices = row_indices;
    prob->quadratic_constraint_offsets = offsets;
    prob->quadratic_constraint_rows = rows;
    prob->quadratic_constraint_cols = cols;
    prob->quadratic_constraint_values = values;
    return 0;
}

static void free_parser_state(MpsParserState *state)
{
    if (!state)
        return;

    namemap_free(&state->row_map);
    namemap_free(&state->col_map);
    namemap_free(&state->free_rows);

    if (state->buffered_rows)
    {
        for (size_t i = 0; i < state->num_buffered_rows; ++i)
        {
            free(state->buffered_rows[i].name);
        }
        free(state->buffered_rows);
    }

    free(state->coo_matrix.row_indices);
    free(state->coo_matrix.col_indices);
    free(state->coo_matrix.values);

    free(state->coo_matrix_q.row_indices);
    free(state->coo_matrix_q.col_indices);
    free(state->coo_matrix_q.values);
    free(state->qc_entries.constraint);
    free(state->qc_entries.rows);
    free(state->qc_entries.cols);
    free(state->qc_entries.values);
    free(state->qc_rows);
    free(state->qc_by_row);

    free(state->constraint_types);
    free(state->objective_coeffs);
    free(state->var_lower_bounds);
    free(state->var_upper_bounds);
    free(state->col_binary_default);
    free(state->col_has_lower_bound);
    free(state->constraint_lower_bounds);
    free(state->constraint_upper_bounds);
    free(state->objective_row_name);
    free(state->current_col_name);
}
