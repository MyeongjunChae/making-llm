/* cli.h -- tiny argument helpers shared by the subcommands. */
#ifndef CLI_H
#define CLI_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
static double now_seconds(void) { return (double)GetTickCount64() / 1000.0; }
#else
#include <time.h>
static double now_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
#endif

static const char *arg_str(int argc, char **argv, const char *name, const char *def) {
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], name) == 0 && i + 1 < argc) return argv[i + 1];
    }
    return def;
}

static int arg_int(int argc, char **argv, const char *name, int def) {
    const char *s = arg_str(argc, argv, name, NULL);
    return s ? atoi(s) : def;
}

static long long arg_ll(int argc, char **argv, const char *name, long long def) {
    const char *s = arg_str(argc, argv, name, NULL);
    return s ? atoll(s) : def;
}

static float arg_float(int argc, char **argv, const char *name, float def) {
    const char *s = arg_str(argc, argv, name, NULL);
    return s ? (float)atof(s) : def;
}

static int arg_flag(int argc, char **argv, const char *name) {
    for (int i = 2; i < argc; i++) if (strcmp(argv[i], name) == 0) return 1;
    return 0;
}

#endif /* CLI_H */
