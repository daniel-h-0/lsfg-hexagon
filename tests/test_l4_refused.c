/* SPDX-License-Identifier: GPL-3.0-or-later */

/* A DLL whose LSFG 4 cannot be used is read once a minute: a host that asks again is told the same without its shaders being read
 * again, until the DLL is another one. The DLLs here are made up: a resource section with 401..432, each an empty DXBC module.
 *   test_l4_refused <an empty folder> */
#include "lsfg_npu_local.c"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { FIRST = 401, SHADERS = 32, HEADERS = 0x200, SECTION = 0x1000, NAMES = 0x20, LANGUAGES = 0x200, ENTRIES = 0x600, DATA = 0x800, EACH = 32,
       BYTES = HEADERS + DATA + EACH };
static int translated, bad;
#define CHECK(c) do { if (!(c)) { printf("FAILED line %d: %s (%s)\n", __LINE__, #c, why); bad++; } } while (0)

int lsfg_npu_translate_dxbc(const uint8_t *dxbc, size_t n, uint32_t **words, size_t *nwords) {
    (void)dxbc; (void)n; (void)words; (void)nwords;
    translated++;
    return 1;
}

static void put(uint8_t *p, uint32_t v) { for (int i = 0; i < 4; i++) p[i] = (uint8_t)(v >> (8 * i)); }
static void write_dll(const char *path, int first, uint8_t mark) {
    static uint8_t d[BYTES];
    memset(d, 0, sizeof d);
    memcpy(d, "MZ", 2); put(d + 0x3C, 0x40);
    memcpy(d + 0x40, "PE", 2); d[0x46] = 1;                     /* one section */
    d[0x54] = 128; d[0x58] = 0x0B; d[0x59] = 2;                 /* PE32+, its optional header of 128 bytes */
    put(d + 0x58 + 112 + 16, SECTION);
    uint8_t *s = d + 0x58 + 128, *r = d + HEADERS;
    put(s + 8, BYTES - HEADERS); put(s + 12, SECTION); put(s + 16, BYTES - HEADERS); put(s + 20, HEADERS);
    r[14] = 1; put(r + 16, 10); put(r + 20, 0x80000000u | NAMES);
    r[NAMES + 14] = SHADERS;
    for (int i = 0; i < SHADERS; i++) {
        const uint32_t language = LANGUAGES + 24 * (uint32_t)i, entry = ENTRIES + 16 * (uint32_t)i;
        put(r + NAMES + 16 + 8 * i, (uint32_t)(first + i)); put(r + NAMES + 20 + 8 * i, 0x80000000u | language);
        r[language + 14] = 1; put(r + language + 20, entry);
        put(r + entry, SECTION + DATA); put(r + entry + 4, EACH);
    }
    memcpy(r + DATA, "DXBC", 4); r[DATA + 4] = mark;            /* (its checksum: no pass reads it) */
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(d, 1, sizeof d, f) != sizeof d || fclose(f)) { perror(path); exit(1); }
}

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    char dll[500], params[500], why[200], first[200];
    snprintf(dll, sizeof dll, "%s/Lossless.dll", argv[1]);
    snprintf(params, sizeof params, "%s/params", argv[1]);
    lsfg_npu_local_config cfg;
    lsfg_npu_local_config_init(&cfg);
    cfg.dll_path = dll; cfg.params_dir = params;

    write_dll(dll, FIRST, 1);
    CHECK(!lsfg_npu_local_check_dll_l4(&cfg, why, sizeof why) && translated == 1 && strstr(why, "does not translate"));
    memcpy(first, why, sizeof first);
    for (int i = 0; i < 3; i++) CHECK(!lsfg_npu_local_check_dll_l4(&cfg, why, sizeof why) && translated == 1 && !strcmp(why, first));

    l4_refused.until = now_s();                                 /* a minute later */
    CHECK(!lsfg_npu_local_check_dll_l4(&cfg, why, sizeof why) && translated == 2 && !strcmp(why, first));
    CHECK(!lsfg_npu_local_check_dll_l4(&cfg, why, sizeof why) && translated == 2);

    write_dll(dll, FIRST, 2);                                   /* another DLL is read */
    CHECK(!lsfg_npu_local_check_dll_l4(&cfg, why, sizeof why) && translated == 3);
    CHECK(!lsfg_npu_local_check_dll_l4(&cfg, why, sizeof why) && translated == 3);

    write_dll(dll, FIRST + 1, 2);                               /* one without shader 401 */
    for (int i = 0; i < 2; i++) CHECK(!lsfg_npu_local_check_dll_l4(&cfg, why, sizeof why) && translated == 3 && strstr(why, "has no LSFG 4"));
    printf("%d failed\n", bad);
    return bad != 0;
}
