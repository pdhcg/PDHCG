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

#pragma once

#include <float.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>

/* The fast path needs plain double arithmetic: no extended precision and no
   rewriting of a division into a multiply by the reciprocal. */
#if defined(FLT_EVAL_METHOD) && FLT_EVAL_METHOD == 0 && !defined(__FAST_MATH__)
#define PDHCG_PARSE_FAST_PATH 1
#else
#define PDHCG_PARSE_FAST_PATH 0
#endif

/* Parse a number exactly as strtod does, including where parsing stops.
   Decimals with a significand of at most 2^53 and a decimal exponent in
   [-22, 22] take Clinger's fast path: both operands are exact, so one
   correctly rounded multiply or divide gives strtod's result. Everything
   else, such as long significands, hexadecimal, inf and nan, calls strtod. */
static inline double pdhcg_parse_double(const char *text, char **end)
{
    static const double powers[] = {1e0,  1e1,  1e2,  1e3,  1e4,  1e5,  1e6,  1e7,  1e8,  1e9,  1e10, 1e11,
                                    1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22};
    const uint64_t limit = UINT64_C(1) << 53;
    if (!PDHCG_PARSE_FAST_PATH)
        return strtod(text, end);
    const char *p = text;
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r' || *p == '\v' || *p == '\f')
        p++;
    bool negative = false;
    if (*p == '+' || *p == '-')
        negative = *p++ == '-';
    if (p[0] == '0' && (p[1] == 'x' || p[1] == 'X'))
        return strtod(text, end);

    uint64_t significand = 0;
    int exponent = 0;
    int digits = 0;
    for (; *p >= '0' && *p <= '9'; ++p, ++digits)
    {
        if (significand > limit / 10)
            return strtod(text, end);
        significand = significand * 10 + (uint64_t)(*p - '0');
    }
    if (*p == '.')
    {
        for (++p; *p >= '0' && *p <= '9'; ++p, ++digits, --exponent)
        {
            if (significand > limit / 10)
                return strtod(text, end);
            significand = significand * 10 + (uint64_t)(*p - '0');
        }
    }
    if (digits == 0)
        return strtod(text, end);
    if (*p == 'e' || *p == 'E')
    {
        const char *q = p + 1;
        bool exponent_negative = false;
        if (*q == '+' || *q == '-')
            exponent_negative = *q++ == '-';
        if (*q < '0' || *q > '9')
            return strtod(text, end);
        int value = 0;
        for (; *q >= '0' && *q <= '9'; ++q)
        {
            if (value > 1000)
                return strtod(text, end);
            value = value * 10 + (*q - '0');
        }
        exponent += exponent_negative ? -value : value;
        p = q;
    }
    if (significand > limit || exponent < -22 || exponent > 22)
        return strtod(text, end);

    double result = (double)significand;
    result = exponent < 0 ? result / powers[-exponent] : result * powers[exponent];
    if (end)
        *end = (char *)p;
    return negative ? -result : result;
}
