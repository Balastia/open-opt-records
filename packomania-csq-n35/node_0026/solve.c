// SPDX-License-Identifier: MIT
// Author: @guillaume-ottolini
// Parent node: 1
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

enum { N = 35, TRIALS = 36, STEPS = 1200 };
typedef struct { double x, y; } Point;

static uint32_t state = 391884713;

static double random_unit(void) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return (double)state / 4294967296.0;
}

static double score(const Point p[N]) {
    double wall = 0.5;
    double separation2 = 1.0;
    for (int i = 0; i < N; ++i) {
        wall = fmin(wall, fmin(fmin(p[i].x, 1.0 - p[i].x),
                              fmin(p[i].y, 1.0 - p[i].y)));
        for (int j = 0; j < i; ++j) {
            double dx = p[i].x - p[j].x;
            double dy = p[i].y - p[j].y;
            separation2 = fmin(separation2, dx * dx + dy * dy);
        }
    }
    return fmin(wall, 0.5 * sqrt(separation2));
}

static void relax(Point p[N], double radius) {
    const double diameter = 2.0 * radius;
    const double cutoff = diameter * diameter;
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < i; ++j) {
            double dx = p[i].x - p[j].x;
            double dy = p[i].y - p[j].y;
            double distance2 = dx * dx + dy * dy;
            if (distance2 > 0.0 && distance2 < cutoff) {
                double scale = 0.51 * (diameter / sqrt(distance2) - 1.0);
                p[i].x += dx * scale;
                p[i].y += dy * scale;
                p[j].x -= dx * scale;
                p[j].y -= dy * scale;
            }
        }
    }
    for (int i = 0; i < N; ++i) {
        p[i].x = fmax(radius, fmin(1.0 - radius, p[i].x));
        p[i].y = fmax(radius, fmin(1.0 - radius, p[i].y));
    }
}

int main(void) {
    Point best[N];
    for (int i = 0; i < N; ++i) {
        if (scanf("%lf %lf", &best[i].x, &best[i].y) != 2)
            return 1;
    }
    double best_radius = score(best);
    for (int trial = 0; trial < TRIALS; ++trial) {
        Point current[N];
        memcpy(current, best, sizeof current);
        for (int i = 0; i < N; ++i) {
            double jitter = trial ? 0.013 + 0.003 * (trial % 8) : 0.0004;
            current[i].x += jitter * (random_unit() - 0.5);
            current[i].y += jitter * (random_unit() - 0.5);
        }
        double target = best_radius + 0.0014;
        for (int step = 0; step < STEPS; ++step) {
            relax(current, target);
            if (step % 4 != 0)
                continue;
            double radius = score(current);
            if (radius > best_radius) {
                best_radius = radius;
                memcpy(best, current, sizeof best);
            }
            if (step % 60 == 0) {
                double lift = step < 420 ? 0.0012 : 0.00016;
                target = fmax(best_radius + 0.000015, radius + lift);
            }
        }
    }
    puts("{\"points\":[");
    for (int i = 0; i < N; ++i)
        printf(" [%.17g,%.17g]%s\n", best[i].x, best[i].y, i == N - 1 ? "" : ",");
    puts("]}");
    return 0;
}
