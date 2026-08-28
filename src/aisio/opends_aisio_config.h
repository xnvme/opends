/* SPDX-License-Identifier: BSD-3-Clause */
/*
 * The aisio backend's configuration, read from the environment at driver
 * open. The driver consumes the values and never reads the environment
 * itself.
 */
#ifndef OPENDS_AISIO_CONFIG_H_
#define OPENDS_AISIO_CONFIG_H_

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define AISIO_CONFIG_MOUNT_MAXLEN 256

struct aisio_config {
	/* multi-process group the HOMI server is primary of */
	uint32_t homi_id;
	int n_io_threads; /* process total, split over the devices */
	uint32_t queue_depth;
	uint32_t idle_spin_us;
	bool busy_spin;
	uint64_t cpu_mask;
	bool assume_aligned_only;
	bool read_admission; /* a read that jumps waits, see admit_read() */
	bool raw_block_enabled;
	size_t host_heap_nbytes;
	size_t device_heap_nbytes;
	size_t write_buf_nbytes; /* pinned host buf a write is staged through */
	int write_bufs;          /* most buffers the driver pins */
};

/* What does not depend on the devices of the group. Returns 0, or -EINVAL
 * after a message on stderr. */
int opends_aisio_config_read(struct aisio_config *cfg);

/* The I/O threads and the write buffers the environment did not set, which
 * follow the number of devices. Returns 0, or -EINVAL after a message. */
int opends_aisio_config_devices(struct aisio_config *cfg, int n_devices);

/* The I/O threads of device di. The split is even, and the first devices
 * take what is left over. */
int opends_aisio_config_device_threads(const struct aisio_config *cfg, int di,
                                       int n_devices);

/* The mountpoint of device di, empty when it has none. Returns 0, or -EINVAL
 * after a message. */
int opends_aisio_config_mount(const struct aisio_config *cfg, int di,
                              int n_devices, char *out, size_t out_len);

#endif /* OPENDS_AISIO_CONFIG_H_ */
