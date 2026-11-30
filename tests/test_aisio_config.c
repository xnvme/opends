/* SPDX-License-Identifier: BSD-3-Clause */
/*
 * The aisio backend's reading of its environment, on a table of stub
 * accelerator ops. The reading needs no drive and no accelerator.
 */
#define _GNU_SOURCE

#include "aisio/opends_aisio_config.h"
#include "accel/opends_accel.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures;

static void
check(int cond, const char *msg)
{
	printf("  %-52s %s\n", msg, cond ? "ok" : "FAIL");
	if (!cond) {
		failures++;
	}
}

static int
stub_load(void)
{
	return 0;
}

static int
stub_host_pin(void *host, size_t bytes, opends_accel_devptr_t *dptr)
{
	(void)host;
	(void)bytes;
	(void)dptr;
	return 0;
}

static void
stub_host_unpin(void *host)
{
	(void)host;
}

static int
stub_copy_to_dev_async(void *dst, const void *src, size_t bytes)
{
	(void)dst;
	(void)src;
	(void)bytes;
	return 0;
}

static int
stub_copy_from_dev_async(void *dst, const void *src, size_t bytes,
                         opends_accel_stream_t s)
{
	(void)dst;
	(void)src;
	(void)bytes;
	(void)s;
	return 0;
}

static int
stub_stream_value32(opends_accel_stream_t s, opends_accel_devptr_t addr,
                    uint32_t value)
{
	(void)s;
	(void)addr;
	(void)value;
	return 0;
}

static int
stub_stage_stream(opends_accel_devptr_t desc, opends_accel_devptr_t turn,
                  opends_accel_devptr_t landed, opends_accel_stream_t stream)
{
	(void)desc;
	(void)turn;
	(void)landed;
	(void)stream;
	return 0;
}

static bool
stub_ptr_is_dev(const void *ptr)
{
	(void)ptr;
	return true;
}

static struct opends_accel_ops stub_ops = {
        .load = stub_load,
        .ptr_is_dev = stub_ptr_is_dev,
        .host_pin = stub_host_pin,
        .host_unpin = stub_host_unpin,
        .copy_to_dev_async = stub_copy_to_dev_async,
        .copy_from_dev_async = stub_copy_from_dev_async,
        .stream_write_value32 = stub_stream_value32,
        .stream_wait_value32_geq = stub_stream_value32,
        .stage_stream = stub_stage_stream,
};

const struct opends_accel_ops *const opends_accel = &stub_ops;

/* Read the configuration for a group of n_devices with the worker setting
 * as given. NULL unsets the worker setting. */
static int
read_cfg(struct aisio_config *cfg, int n_devices, const char *per_drive)
{
	int err;

	if (per_drive) {
		setenv("OPENDS_AISIO_WORKERS_PER_DRIVE", per_drive, 1);
	} else {
		unsetenv("OPENDS_AISIO_WORKERS_PER_DRIVE");
	}
	err = opends_aisio_config_read(cfg);
	if (err < 0) {
		return err;
	}
	return opends_aisio_config_devices(cfg, n_devices);
}

static void
test_default(void)
{
	struct aisio_config cfg;
	int err;

	setenv("OPENDS_HOMI_MNT", "/mnt", 1);
	unsetenv("OPENDS_AISIO_RAW_BLOCK");
	unsetenv("OPENDS_AISIO_WRITE_BUFS");
	unsetenv("OPENDS_AISIO_IO_THREADS");
	err = read_cfg(&cfg, 1, NULL);
	check(err == 0 && cfg.workers_per_drive[OPENDS_MEM_GPU] == 1 &&
	              cfg.n_workers == 1 && cfg.gpu_ordinal == -1,
	      "default: one worker for the current GPU");
	err = read_cfg(&cfg, 3, NULL);
	check(err == 0 && cfg.n_workers == 3,
	      "default on three devices: one worker each");
}

static void
test_workers_per_drive(void)
{
	struct aisio_config cfg;
	int err;

	err = read_cfg(&cfg, 2, "gpu0=3");
	check(err == 0 && cfg.n_workers == 6 && cfg.gpu_ordinal == 0,
	      "gpu0=3 on two devices: six workers");
	check(err == 0 && cfg.write_bufs == 24,
	      "default: four write buffers for each worker");
	check(opends_aisio_config_gpu(&cfg, 0) == 0, "gpu0 on GPU 0 accepted");
	check(opends_aisio_config_gpu(&cfg, 1) < 0, "gpu0 on GPU 1 refused");

	err = read_cfg(&cfg, 1, "gpu=4");
	check(err == 0 && cfg.n_workers == 4 && cfg.gpu_ordinal == -1,
	      "gpu=4: four workers for the current GPU");
	check(opends_aisio_config_gpu(&cfg, 1) == 0, "gpu on any GPU accepted");

	err = read_cfg(&cfg, 1, "gpu0=16");
	check(err == 0 && cfg.n_workers == 16, "16 workers on a drive");
	err = read_cfg(&cfg, 1, "gpu0=17");
	check(err < 0, "more than 16 workers on a drive refused");
	err = read_cfg(&cfg, 1, "gpu0");
	check(err < 0, "a key with no count refused");
	err = read_cfg(&cfg, 1, "gpu0=0");
	check(err < 0, "a value with no workers refused");
	err = read_cfg(&cfg, 1, "gpux=1");
	check(err < 0, "a malformed ordinal refused");
	err = read_cfg(&cfg, 1, "disk=2");
	check(err < 0, "an unknown key refused");
	err = read_cfg(&cfg, 1, "gpu0=1,gpu0=4");
	check(err < 0, "a GPU key given twice refused");
	err = read_cfg(&cfg, 1, "gpu0=2,gpu1=3");
	check(err < 0, "two GPU keys refused");
}

static void
test_cpu_workers(void)
{
	struct aisio_config cfg;
	int err;

	err = read_cfg(&cfg, 2, NULL);
	check(err == 0 && cfg.workers_per_drive[OPENDS_MEM_CPU] == 0 &&
	              cfg.n_workers == 2,
	      "CPU memory is off by default");
	err = read_cfg(&cfg, 2, "gpu0=1,cpu0=2");
	check(err == 0 && cfg.n_workers == 6,
	      "gpu0=1,cpu0=2 on two devices: six workers");
	err = read_cfg(&cfg, 1, "gpu0=3,cpu=1");
	check(err == 0 && cfg.workers_per_drive[OPENDS_MEM_CPU] == 1 &&
	              cfg.n_workers == 4,
	      "cpu alone is cpu0");
	err = read_cfg(&cfg, 1, "gpu0=2,cpu0=0");
	check(err == 0 && cfg.workers_per_drive[OPENDS_MEM_CPU] == 0 &&
	              cfg.n_workers == 2,
	      "a count of zero gives the memory no workers");
	err = read_cfg(&cfg, 1, "cpu0=2");
	check(err < 0, "a value with no GPU key refused");
	err = read_cfg(&cfg, 1, "gpu0=0,cpu0=0");
	check(err < 0, "a value with no workers in both memories refused");
	err = read_cfg(&cfg, 1, "gpu0=2,cpu1=2");
	check(err < 0, "another node than cpu0 refused");
	err = read_cfg(&cfg, 1, "gpu0=2,cpu0=16");
	check(err == 0 && cfg.n_workers == 18, "16 CPU workers on a drive");
	err = read_cfg(&cfg, 1, "gpu0=2,cpu0=17");
	check(err < 0, "more than 16 CPU workers on a drive refused");
	err = read_cfg(&cfg, 1, "gpu0=2,cpu0=1,cpu=2");
	check(err < 0, "two CPU keys refused");
}

/* A driver without GPU workers reads no accelerator op, and ptr_is_dev is
 * wanted only where both memories have workers. */
static void
test_cpu_only(void)
{
	struct opends_accel_ops saved = stub_ops;
	struct aisio_config cfg;
	int err;

	err = read_cfg(&cfg, 2, "gpu0=0,cpu0=2");
	check(err == 0 && cfg.workers_per_drive[OPENDS_MEM_GPU] == 0 &&
	              cfg.workers_per_drive[OPENDS_MEM_CPU] == 2 &&
	              cfg.n_workers == 4,
	      "gpu0=0,cpu0=2 on two devices: four CPU workers");
	err = read_cfg(&cfg, 1, "gpu=0,cpu=1");
	check(err == 0 && cfg.n_workers == 1, "gpu=0 is a GPU key too");

	memset(&stub_ops, 0, sizeof(stub_ops));
	err = read_cfg(&cfg, 1, "gpu0=0,cpu0=2");
	check(err == 0, "CPU workers alone need no accelerator op");
	err = read_cfg(&cfg, 1, "gpu0=1");
	check(err < 0, "GPU workers without their accelerator ops refused");

	stub_ops = saved;
	stub_ops.ptr_is_dev = NULL;
	err = read_cfg(&cfg, 1, "gpu0=1,cpu0=2");
	check(err < 0, "both memories without ptr_is_dev refused");
	err = read_cfg(&cfg, 1, "gpu0=1");
	check(err == 0, "GPU workers alone need no ptr_is_dev");
	stub_ops = saved;
}

/* OPENDS_AISIO_IO_THREADS is the old setting, a total for the process. */
static void
test_io_threads(void)
{
	struct aisio_config cfg;
	int err;

	setenv("OPENDS_AISIO_IO_THREADS", "8", 1);
	err = read_cfg(&cfg, 1, NULL);
	check(err == 0 && cfg.workers_per_drive[OPENDS_MEM_GPU] == 8 &&
	              cfg.n_workers == 8 && cfg.gpu_ordinal == -1,
	      "IO_THREADS=8 on one device: eight workers");
	err = read_cfg(&cfg, 2, NULL);
	check(err == 0 && cfg.workers_per_drive[OPENDS_MEM_GPU] == 4 &&
	              cfg.n_workers == 8,
	      "IO_THREADS=8 on two devices: four each");
	check(err == 0 && cfg.write_bufs == 32,
	      "IO_THREADS=8: four write buffers for each worker");
	err = read_cfg(&cfg, 3, NULL);
	check(err < 0, "a total that does not divide refused");
	setenv("OPENDS_AISIO_IO_THREADS", "2", 1);
	err = read_cfg(&cfg, 4, NULL);
	check(err < 0, "a total below the device count refused");
	setenv("OPENDS_AISIO_IO_THREADS", "16", 1);
	err = read_cfg(&cfg, 1, NULL);
	check(err < 0, "a total above 15 refused");
	setenv("OPENDS_AISIO_IO_THREADS", "8", 1);
	err = read_cfg(&cfg, 2, "gpu0=4");
	check(err == 0 && cfg.n_workers == 8 && cfg.gpu_ordinal == 0,
	      "both settings in agreement accepted");
	err = read_cfg(&cfg, 2, "gpu0=2");
	check(err < 0, "both settings in disagreement refused");
	unsetenv("OPENDS_AISIO_IO_THREADS");
}

/* The mount of device di of n_devices, "" when the device has none. first and
 * second are the variables of the first two devices, and NULL unsets one. */
static int
mount_of(const char *first, const char *second, const char *raw_block, int di,
         int n_devices, char *mount, size_t len)
{
	struct aisio_config cfg;
	int err;

	if (first) {
		setenv("OPENDS_HOMI_MNT", first, 1);
	} else {
		unsetenv("OPENDS_HOMI_MNT");
	}
	if (second) {
		setenv("OPENDS_HOMI_MNT_1", second, 1);
	} else {
		unsetenv("OPENDS_HOMI_MNT_1");
	}
	if (raw_block) {
		setenv("OPENDS_AISIO_RAW_BLOCK", raw_block, 1);
	} else {
		unsetenv("OPENDS_AISIO_RAW_BLOCK");
	}
	err = read_cfg(&cfg, n_devices, NULL);
	if (err < 0) {
		return err;
	}
	return opends_aisio_config_mount(&cfg, di, n_devices, mount, len);
}

static void
test_mounts(void)
{
	char mount[AISIO_CONFIG_MOUNT_MAXLEN];
	int err;

	err = mount_of("/mnt/a", NULL, NULL, 0, 1, mount, sizeof(mount));
	check(err == 0 && !strcmp(mount, "/mnt/a"), "one mount, one device");
	err = mount_of("/mnt/a,b", NULL, NULL, 0, 1, mount, sizeof(mount));
	check(err == 0 && !strcmp(mount, "/mnt/a,b"), "a comma in a mount");
	err = mount_of("/mnt/a", "/mnt/b", NULL, 0, 2, mount, sizeof(mount));
	check(err == 0 && !strcmp(mount, "/mnt/a"), "the mount of the first");
	err = mount_of("/mnt/a", "/mnt/b", NULL, 1, 2, mount, sizeof(mount));
	check(err == 0 && !strcmp(mount, "/mnt/b"), "the mount of the second");
	err = mount_of("/mnt/a", NULL, NULL, 1, 2, mount, sizeof(mount));
	check(err < 0, "no mount for the second device refused");
	err = mount_of("/mnt/a", "/mnt/b", NULL, 0, 1, mount, sizeof(mount));
	check(err < 0, "a mount for a device the group lacks refused");
	err = mount_of("/mnt/a", NULL, "1", 1, 2, mount, sizeof(mount));
	check(err == 0 && !mount[0], "no mount for a device in raw block mode");
	err = mount_of(NULL, NULL, "1", 0, 2, mount, sizeof(mount));
	check(err == 0 && !mount[0], "no mount at all in raw block mode");
	err = mount_of(NULL, NULL, NULL, 0, 1, mount, sizeof(mount));
	check(err < 0, "no mount outside raw block mode refused");
	err = mount_of("/mnt/a", "/mnt/b", NULL, 1, 2, mount, 4);
	check(err < 0, "a mount longer than its buffer refused");
}

int
main(void)
{
	test_default();
	test_workers_per_drive();
	test_cpu_workers();
	test_cpu_only();
	test_io_threads();
	test_mounts();
	if (failures) {
		printf("%d check(s) failed\n", failures);
		return 1;
	}
	printf("all ok\n");
	return 0;
}
