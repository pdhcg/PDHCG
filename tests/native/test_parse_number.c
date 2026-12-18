/*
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

#include "parse_number.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures;

/* pdhcg_parse_double must return strtod's bits and stop where strtod stops. */
static void check_same_as_strtod(const char *text)
{
    char *expected_end;
    char *actual_end;
    double expected = strtod(text, &expected_end);
    double actual = pdhcg_parse_double(text, &actual_end);
    int same_value = memcmp(&expected, &actual, sizeof(double)) == 0 || (expected != expected && actual != actual);
    if (!same_value || expected_end != actual_end)
    {
        if (failures++ < 10)
            fprintf(stderr,
                    "'%s': strtod gives %.17g ending at %td, parser gives %.17g ending at %td\n",
                    text,
                    expected,
                    expected_end - text,
                    actual,
                    actual_end - text);
    }
}

static uint64_t next_random(uint64_t *state)
{
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    return *state;
}

int main(void)
{
    static const char *const cases[] = {
        "0",          "-0",         "+0.0",         "1",          "-1",        "1.5",       "-2.25",
        ".5",         "5.",         ".",            "-.",         "",          "   42",     "\t-7.5e3",
        "1e",         "1e+",        "1e-",          "1E22",       "1e23",      "1e-22",     "1e-23",
        "1.5abc",     "2e10x",      "0.000001",     "123456789012345678901234", "9007199254740992",
        "9007199254740993",         "4.9e-324",     "1.7976931348623157e308",   "1e400",     "1e-400",
        "inf",        "-Infinity",  "nan",          "0x1p3",      "-0X10",     "1e0001",    "00012.5000",
        "0.1",        "0.2",        "0.3",          "3.14159265358979", "2.718281828459045", "1e15",
        "-1.25E-07",  "+.75",       "12e+3",        "8.0000000000000001",
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i)
        check_same_as_strtod(cases[i]);

    uint64_t state = 88172645463325252ull;
    char text[64];
    for (int i = 0; i < 200000; ++i)
    {
        uint64_t a = next_random(&state);
        uint64_t b = next_random(&state);
        switch (i % 5)
        {
            case 0:
                snprintf(text, sizeof(text), "%.*g", 1 + (int)(a % 17), (double)(b >> 11) * 0x1p-53 * 1e3);
                break;
            case 1:
                snprintf(text, sizeof(text), "%s%llu.%llu", a % 2 ? "-" : "", (unsigned long long)(a % 1000000),
                         (unsigned long long)(b % 100000000000ull));
                break;
            case 2:
                snprintf(text, sizeof(text), "%llue%d", (unsigned long long)(a % 100000000000000000ull),
                         (int)(b % 61) - 30);
                break;
            case 3:
                snprintf(text, sizeof(text), "%.9g", (double)(a % 2000001) / 1e6 - 1.0);
                break;
            default:
                snprintf(text, sizeof(text), "%llu", (unsigned long long)(a >> (b % 64)));
                break;
        }
        check_same_as_strtod(text);
    }

    if (failures)
    {
        fprintf(stderr, "%d mismatches against strtod\n", failures);
        return 1;
    }
    return 0;
}
