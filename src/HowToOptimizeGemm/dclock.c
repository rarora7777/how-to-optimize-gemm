#include <stdio.h>
#include <stdlib.h>
#include <time.h>

double dclock(void)
{
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now) != 0) {
        perror("clock_gettime");
        exit(EXIT_FAILURE);
    }
    return (double) now.tv_sec + (double) now.tv_nsec * 1.0e-9;
}
