/*
 * cnuassmi - Cnuas System Management Interface
 * SPDX-License-Identifier: GPL-2.0-or-later OR MIT
 *
 * Equivalent of nvidia-smi for the CnuasGPU.
 *
 * Default invocation prints a table over all visible CnuasGPU devices.
 * --query-gpu / --format selects machine-readable output.
 * --loop=N repeats every N seconds (Ctrl-C to exit).
 *
 * Built on libcnuasrt for device enumeration and properties; queries
 * the same sysfs attributes that the kernel driver exports
 * (/sys/class/cnuasgpu/cnuasgpuN/) for live "used memory" without needing
 * an extra ioctl.
 */
#include <ctype.h>
#include <errno.h>
#include <getopt.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "cnuasrt.h"

#define CNUASSMI_VERSION "0.1.0"

enum out_format {
	OUT_TABLE = 0,
	OUT_CSV,
	OUT_JSON,
};

struct gpu_snapshot {
	int                   index;
	struct cnuasDeviceProp prop;
	uint64_t              devmem_used;
	int                   link_up;     /* -1 = unknown */
	int                   link_rx_ready;
};

static volatile sig_atomic_t g_stop;

static void on_sigint(int sig)
{
	(void)sig;
	g_stop = 1;
}

static int read_sysfs_u64(int gpu_minor, const char *attr, uint64_t *out)
{
	char path[128];
	snprintf(path, sizeof(path),
	         "/sys/class/cnuasgpu/cnuasgpu%d/%s", gpu_minor, attr);
	FILE *f = fopen(path, "r");
	if (!f)
		return -1;
	unsigned long long v = 0;
	int n = fscanf(f, "%llu", &v);
	fclose(f);
	if (n != 1)
		return -1;
	*out = v;
	return 0;
}

static const char *fmt_mib(uint64_t bytes, char *buf, size_t bufsz)
{
	snprintf(buf, bufsz, "%llu MiB",
	         (unsigned long long)(bytes >> 20));
	return buf;
}

static int snapshot(int index, struct gpu_snapshot *s)
{
	memset(s, 0, sizeof(*s));
	s->index = index;
	s->link_up = -1;
	s->link_rx_ready = -1;
	cnuasError_t e = cnuasGetDeviceProperties(&s->prop, index);
	if (e != cnuasSuccess) {
		fprintf(stderr, "cnuassmi: device %d: %s\n",
		        index, cnuasGetErrorString(e));
		return -1;
	}
	if (read_sysfs_u64(index, "devmem_used", &s->devmem_used) < 0)
		s->devmem_used = 0;
	uint64_t v;
	if (read_sysfs_u64(index, "link_up", &v) == 0)
		s->link_up = (int)v;
	if (read_sysfs_u64(index, "link_rx_ready", &v) == 0)
		s->link_rx_ready = (int)v;
	return 0;
}

static void print_header_table(void)
{
	time_t now = time(NULL);
	struct tm tm;
	char ts[64];
	localtime_r(&now, &tm);
	strftime(ts, sizeof(ts), "%a %b %e %H:%M:%S %Y", &tm);
	printf("%s\n", ts);
	printf("+--------------------------------------------------------------------------------------+\n");
	printf("| Cnuas-SMI %-8s         Driver Version: %-8s     Runtime API: %d.%d.%d         |\n",
	       CNUASSMI_VERSION, "0.1.0",
	       CNUASRT_VERSION_MAJOR, CNUASRT_VERSION_MINOR, CNUASRT_VERSION_PATCH);
	printf("|-----------------------------------------+----------------------+----------+---------|\n");
	printf("| GPU  Name                       Rev     | Memory-Usage         | SM/Lanes | CnuasLink  |\n");
	printf("|=========================================+======================+==========+=========|\n");
}

static void print_row_table(const struct gpu_snapshot *s)
{
	char used_buf[32], total_buf[32];
	const char *link;
	fmt_mib(s->devmem_used, used_buf, sizeof(used_buf));
	fmt_mib(s->prop.totalGlobalMem, total_buf, sizeof(total_buf));
	if (s->link_up < 0)         link = "n/a";
	else if (s->link_up == 0)   link = "DOWN";
	else                        link = "UP";
	printf("| %3d  %-25s  %-6u  | %9s / %-8s | %2d / %3d | %-7s |\n",
	       s->index,
	       s->prop.name,
	       s->prop.revision,
	       used_buf, total_buf,
	       s->prop.sm_count,
	       s->prop.lanes_per_sm,
	       link);
}

static void print_footer_table(void)
{
	printf("+-----------------------------------------+----------------------+----------+---------+\n");
}

/*
 * --query-gpu fields supported (subset of nvidia-smi for now):
 *   index, name, gpu_id, sm_count, lanes_per_sm, tensor_size,
 *   memory.total, memory.used, memory.free,
 *   fw_version, revision
 */
struct field {
	const char *name;
	void (*emit)(const struct gpu_snapshot *, FILE *, int json);
};

static void emit_index(const struct gpu_snapshot *s, FILE *f, int json) {
	if (json) fprintf(f, "%d", s->index); else fprintf(f, "%d", s->index);
}
static void emit_name(const struct gpu_snapshot *s, FILE *f, int json) {
	if (json) fprintf(f, "\"%s\"", s->prop.name); else fprintf(f, "%s", s->prop.name);
}
static void emit_gpu_id(const struct gpu_snapshot *s, FILE *f, int json) {
	(void)json; fprintf(f, "%d", s->prop.gpu_id);
}
static void emit_sm(const struct gpu_snapshot *s, FILE *f, int json) {
	(void)json; fprintf(f, "%d", s->prop.sm_count);
}
static void emit_lanes(const struct gpu_snapshot *s, FILE *f, int json) {
	(void)json; fprintf(f, "%d", s->prop.lanes_per_sm);
}
static void emit_tensor(const struct gpu_snapshot *s, FILE *f, int json) {
	(void)json; fprintf(f, "%d", s->prop.tensor_size);
}
static void emit_total(const struct gpu_snapshot *s, FILE *f, int json) {
	(void)json; fprintf(f, "%llu",
	                    (unsigned long long)(s->prop.totalGlobalMem >> 20));
}
static void emit_used(const struct gpu_snapshot *s, FILE *f, int json) {
	(void)json; fprintf(f, "%llu",
	                    (unsigned long long)(s->devmem_used >> 20));
}
static void emit_free(const struct gpu_snapshot *s, FILE *f, int json) {
	(void)json;
	uint64_t free_b = s->prop.totalGlobalMem > s->devmem_used
	                ? s->prop.totalGlobalMem - s->devmem_used : 0;
	fprintf(f, "%llu", (unsigned long long)(free_b >> 20));
}
static void emit_fw(const struct gpu_snapshot *s, FILE *f, int json) {
	if (json) fprintf(f, "\"0x%08x\"", s->prop.fw_version);
	else      fprintf(f, "0x%08x",     s->prop.fw_version);
}
static void emit_rev(const struct gpu_snapshot *s, FILE *f, int json) {
	(void)json; fprintf(f, "%u", s->prop.revision);
}
static void emit_link_up(const struct gpu_snapshot *s, FILE *f, int json) {
	(void)json;
	fprintf(f, "%d", s->link_up < 0 ? -1 : s->link_up);
}
static void emit_link_rx_ready(const struct gpu_snapshot *s, FILE *f, int json) {
	(void)json;
	fprintf(f, "%d", s->link_rx_ready < 0 ? -1 : s->link_rx_ready);
}

static const struct field FIELDS[] = {
	{ "index",         emit_index  },
	{ "name",          emit_name   },
	{ "gpu_id",        emit_gpu_id },
	{ "sm_count",      emit_sm     },
	{ "lanes_per_sm",  emit_lanes  },
	{ "tensor_size",   emit_tensor },
	{ "memory.total",  emit_total  },
	{ "memory.used",   emit_used   },
	{ "memory.free",   emit_free   },
	{ "fw_version",    emit_fw     },
	{ "revision",      emit_rev    },
	{ "link.up",       emit_link_up },
	{ "link.rx_ready", emit_link_rx_ready },
	{ NULL, NULL }
};

static const struct field *find_field(const char *name)
{
	for (const struct field *f = FIELDS; f->name; f++) {
		if (strcmp(f->name, name) == 0)
			return f;
	}
	return NULL;
}

static int parse_query(const char *spec, const struct field **out, int max)
{
	int n = 0;
	char *dup = strdup(spec);
	if (!dup)
		return -1;
	for (char *tok = strtok(dup, ","); tok; tok = strtok(NULL, ",")) {
		while (*tok == ' ') tok++;
		size_t L = strlen(tok);
		while (L && tok[L-1] == ' ') tok[--L] = 0;
		const struct field *f = find_field(tok);
		if (!f) {
			fprintf(stderr, "cnuassmi: unknown field '%s'\n", tok);
			free(dup);
			return -1;
		}
		if (n >= max) {
			fprintf(stderr, "cnuassmi: too many fields\n");
			free(dup);
			return -1;
		}
		out[n++] = f;
	}
	free(dup);
	return n;
}

static void emit_csv(const struct gpu_snapshot *snaps, int n_snaps,
                     const struct field **fields, int n_fields,
                     int header)
{
	if (header) {
		for (int i = 0; i < n_fields; i++) {
			if (i) fputs(", ", stdout);
			fputs(fields[i]->name, stdout);
		}
		fputc('\n', stdout);
	}
	for (int i = 0; i < n_snaps; i++) {
		for (int j = 0; j < n_fields; j++) {
			if (j) fputs(", ", stdout);
			fields[j]->emit(&snaps[i], stdout, 0);
		}
		fputc('\n', stdout);
	}
}

static void emit_json(const struct gpu_snapshot *snaps, int n_snaps,
                      const struct field **fields, int n_fields)
{
	fputs("[", stdout);
	for (int i = 0; i < n_snaps; i++) {
		if (i) fputs(",", stdout);
		fputs("{", stdout);
		for (int j = 0; j < n_fields; j++) {
			if (j) fputs(",", stdout);
			fprintf(stdout, "\"%s\":", fields[j]->name);
			fields[j]->emit(&snaps[i], stdout, 1);
		}
		fputs("}", stdout);
	}
	fputs("]\n", stdout);
}

static void usage(FILE *f)
{
	fprintf(f,
"Usage: cnuassmi [OPTIONS]\n"
"\n"
"Print information about CnuasGPU devices on this system.\n"
"\n"
"Options:\n"
"  -L, --list-gpus            One-line listing of each device, then exit.\n"
"      --query-gpu=FIELDS     Comma-separated field list. Implies machine output.\n"
"      --format=FMT           Output format for --query-gpu: csv (default),\n"
"                             csv,noheader, or json.\n"
"  -l, --loop=N               Refresh every N seconds until interrupted.\n"
"      --version              Print cnuassmi version and exit.\n"
"  -h, --help                 Show this help.\n"
"\n"
"Available fields for --query-gpu:\n"
"  index, name, gpu_id, sm_count, lanes_per_sm, tensor_size,\n"
"  memory.total, memory.used, memory.free, fw_version, revision,\n"
"  link.up, link.rx_ready\n"
"\n"
"Examples:\n"
"  cnuassmi\n"
"  cnuassmi --list-gpus\n"
"  cnuassmi --query-gpu=index,name,memory.used,memory.total --format=csv\n"
"  cnuassmi --query-gpu=index,memory.used --format=json\n"
"  cnuassmi -l 1\n"
);
}

int main(int argc, char **argv)
{
	enum out_format fmt = OUT_TABLE;
	int header = 1;
	int loop_sec = 0;
	int list_only = 0;
	const char *query = NULL;

	static const struct option longopts[] = {
		{ "list-gpus",  no_argument,       0, 'L' },
		{ "query-gpu",  required_argument, 0, 'q' },
		{ "format",     required_argument, 0, 'f' },
		{ "loop",       required_argument, 0, 'l' },
		{ "version",    no_argument,       0, 'V' },
		{ "help",       no_argument,       0, 'h' },
		{ 0, 0, 0, 0 }
	};

	int c;
	while ((c = getopt_long(argc, argv, "Ll:hV", longopts, NULL)) != -1) {
		switch (c) {
		case 'L': list_only = 1; break;
		case 'q': query = optarg; break;
		case 'f':
			if (strcmp(optarg, "json") == 0) {
				fmt = OUT_JSON;
			} else if (strncmp(optarg, "csv", 3) == 0) {
				fmt = OUT_CSV;
				if (strstr(optarg, "noheader"))
					header = 0;
			} else {
				fprintf(stderr,
				        "cnuassmi: unknown format '%s'\n", optarg);
				return 2;
			}
			break;
		case 'l':
			loop_sec = atoi(optarg);
			if (loop_sec <= 0) {
				fprintf(stderr,
				        "cnuassmi: --loop requires a positive integer\n");
				return 2;
			}
			break;
		case 'V':
			printf("cnuassmi %s (libcnuasrt %d.%d.%d)\n",
			       CNUASSMI_VERSION,
			       CNUASRT_VERSION_MAJOR,
			       CNUASRT_VERSION_MINOR,
			       CNUASRT_VERSION_PATCH);
			return 0;
		case 'h': usage(stdout); return 0;
		default:  usage(stderr); return 2;
		}
	}

	if (query)
		fmt = (fmt == OUT_TABLE) ? OUT_CSV : fmt;

	signal(SIGINT, on_sigint);

	cnuasError_t e = cnuasInit(0);
	if (e == cnuasErrorNoDevice) {
		fprintf(stderr, "cnuassmi: no CnuasGPU devices found "
		        "(is /dev/cnuasgpu0 present? is cnuasgpu.ko loaded?)\n");
		return 1;
	}
	if (e != cnuasSuccess) {
		fprintf(stderr, "cnuassmi: init failed: %s\n",
		        cnuasGetErrorString(e));
		return 1;
	}

	int n = 0;
	cnuasGetDeviceCount(&n);

	const struct field *fields[16];
	int n_fields = 0;
	if (query) {
		n_fields = parse_query(query, fields,
		                       sizeof(fields)/sizeof(fields[0]));
		if (n_fields < 0)
			return 2;
	}

	do {
		struct gpu_snapshot *snaps = calloc(n, sizeof(*snaps));
		if (!snaps)
			return 1;
		int valid = 0;
		for (int i = 0; i < n; i++) {
			if (snapshot(i, &snaps[i]) == 0)
				valid++;
		}

		if (list_only) {
			for (int i = 0; i < n; i++) {
				char buf[32];
				printf("GPU %d: %s (UUID gpu_id=%d, %s total)\n",
				       snaps[i].index, snaps[i].prop.name,
				       snaps[i].prop.gpu_id,
				       fmt_mib(snaps[i].prop.totalGlobalMem,
				               buf, sizeof(buf)));
			}
		} else if (fmt == OUT_TABLE) {
			print_header_table();
			for (int i = 0; i < n; i++)
				print_row_table(&snaps[i]);
			print_footer_table();
		} else if (fmt == OUT_CSV) {
			emit_csv(snaps, n, fields, n_fields, header);
		} else {
			emit_json(snaps, n, fields, n_fields);
		}

		free(snaps);
		(void)valid;

		if (!loop_sec || g_stop)
			break;

		if (fmt == OUT_TABLE)
			fputc('\n', stdout);
		fflush(stdout);
		sleep(loop_sec);
	} while (!g_stop);

	cnuasShutdown();
	return 0;
}
