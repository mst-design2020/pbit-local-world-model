// Verilator testbench: reads a command script on stdin, drives pgibbs, prints results.
// Commands: J v0..v6 | H e val | S e bit | SEED e val | CLR | RUN k | DUMP
#include "Vpgibbs.h"
#include "verilated.h"
#include <cstdio>
#include <cstring>
#include <cstdint>
static Vpgibbs *t; static uint64_t cyc = 0;
static void tick() { t->clk = 0; t->eval(); t->clk = 1; t->eval(); cyc++; }
static void idle() { t->we_h = t->we_s = t->we_seed = t->we_j = t->clr_acc = t->start = 0; }
int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  t = new Vpgibbs; idle(); t->rst = 1; tick(); t->rst = 0; cyc = 0;
  int E; if (scanf("%d", &E) != 1) return 1;
  char cmd[16];
  while (scanf("%15s", cmd) == 1) {
    idle();
    if (!strcmp(cmd, "J")) { for (int i = 0; i < 7; i++) { long v; scanf("%ld", &v); t->we_j = 1; t->addr = i; t->wdata = (uint32_t)v; tick(); } }
    else if (!strcmp(cmd, "H")) { int e; long v; scanf("%d %ld", &e, &v); t->we_h = 1; t->addr = e; t->wdata = (uint32_t)v; tick(); }
    else if (!strcmp(cmd, "S")) { int e, b; scanf("%d %d", &e, &b); t->we_s = 1; t->addr = e; t->wdata = b; tick(); }
    else if (!strcmp(cmd, "SEED")) { int e; unsigned long v; scanf("%d %lu", &e, &v); t->we_seed = 1; t->addr = e; t->wdata = (uint32_t)v; tick(); }
    else if (!strcmp(cmd, "CLR")) { t->clr_acc = 1; tick(); }
    else if (!strcmp(cmd, "RUN")) { int k; scanf("%d", &k); t->start = 1; t->nsweep = k; tick(); idle(); while (t->busy) tick(); }
    else if (!strcmp(cmd, "DUMP")) {
      printf("CYC %llu\n", (unsigned long long)cyc);
      for (int e = 0; e < E; e++) { t->raddr = e; t->eval(); printf("%d %u\n", (int)t->rstate, (unsigned)t->racc); }
    }
  }
  delete t; return 0;
}
