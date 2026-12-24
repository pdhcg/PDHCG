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

#include "utils.h"

#include <stdio.h>

int main(void)
{
    const int periods[] = {1, 17, 40, 60, 100, 200, 1000, 1001};
    int failures = 0;
    for (size_t p = 0; p < sizeof(periods) / sizeof(periods[0]); ++p)
    {
        int period = periods[p], total = 0;
        bool first_period = false;
        while (total < 20 * period)
        {
            int interval = check_interval(total, period);
            bool valid = interval > 0 && interval <= period && (total < 5 * period || interval == period);
            if (!valid)
            {
                fprintf(stderr, "check interval %d after %d iterations, period %d\n", interval, total, period);
                ++failures;
                break;
            }
            total += interval;
            first_period = first_period || total == period;
        }
        if (!first_period)
        {
            fprintf(stderr, "no check at the end of the first period, period %d\n", period);
            ++failures;
        }
    }
    failures += check_interval(0, 200) != 40 || check_interval(960, 200) != 40 || check_interval(1000, 200) != 200;
    printf("%s\n", failures == 0 ? "PASS" : "FAIL");
    return failures != 0;
}
