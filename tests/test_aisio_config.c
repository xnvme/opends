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

static struct opends_accel_ops stub_ops = {
        .load = stub_load,
        .host_pin = stub_host_pin,
        .host_unpin = stub_host_unpin,
        .copy_to_dev_async = stub_copy_to_dev_async,
        .copy_from_dev_async = stub_copy_from_dev_async,
        .stream_write_value32 = stub_stream_value32,
        .stream_wait_value32_geq = stub_stream_value32,
        .stage_stream = stub_stage_stream,
};

const struct opends_accel_ops *const opends_accel = &stub_ops;

/* Read the configuration for a group of n_devices with the I/O threads as
 * given. NULL unsets the I/O threads. */
static int
read_cfg(struct aisio_config *cfg, int n_devices, const char *io_threads)
{
	int err;

	if (io_threads) {
		setenv("OPENDS_AISIO_IO_THREADS", io_threads, 1);
	} else {
		unsetenv("OPENDS_AISIO_IO_THREADS");
	}
	err = opends_aisio_config_read(cfg);
	if (err < 0) {
		return err;
	}
	return opends_aisio_config_devices(cfg, n_devices);
}

static void
test_io_threads(void)
{
	struct aisio_config cfg;
	int first;
	int second;
	int err;

	setenv("OPENDS_HOMI_MNT", "/mnt", 1);
	unsetenv("OPENDS_AISIO_RAW_BLOCK");
	unsetenv("OPENDS_AISIO_WRITE_BUFS");
	err = read_cfg(&cfg, 1, NULL);
	check(err == 0 && cfg.n_io_threads == 1, "default: one I/O thread");
	err = read_cfg(&cfg, 3, NULL);
	check(err == 0 && cfg.n_io_threads == 3,
	      "default on three devices: one thread each");
	first = opends_aisio_config_device_threads(&cfg, 0, 3);
	second = opends_aisio_config_device_threads(&cfg, 2, 3);
	check(err == 0 && first == 1 && second == 1,
	      "three threads on three devices: one each");
	err = read_cfg(&cfg, 2, "5");
	check(err == 0 && cfg.n_io_threads == 5, "five threads on two devices");
	first = opends_aisio_config_device_threads(&cfg, 0, 2);
	second = opends_aisio_config_device_threads(&cfg, 1, 2);
	check(err == 0 && first == 3 && second == 2,
	      "five threads on two devices: three and two");
	check(err == 0 && cfg.write_bufs == 20,
	      "default: four write buffers for each thread");
	err = read_cfg(&cfg, 3, "2");
	check(err < 0, "fewer threads than devices refused");
	err = read_cfg(&cfg, 16, NULL);
	check(err < 0, "more devices than the most threads refused");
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
	test_io_threads();
	test_mounts();
	if (failures) {
		printf("%d check(s) failed\n", failures);
		return 1;
	}
	printf("all ok\n");
	return 0;
}
