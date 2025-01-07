/* SPDX-License-Identifier: Apache-2.0 */
/*
 * CnuasLink frame encode and decode smoke test (roadmap 8.2a).
 *
 * Two jobs. The first is the ordinary one: prove that a frame round
 * trips and that malformed input is refused with the right status
 * rather than merely refused.
 *
 * The second is to pin the wire format. The definition in
 * lib/libcnuasdev/cnuaslink_frame.h is a restatement of
 * src/cnuaslink/switch/include/cnuaslink_proto.h, which lives in
 * another repository and so cannot be included. A restatement that
 * drifts is worse than no restatement, because the symptom is frames
 * the switch counts as rx_dropped_invalid with nothing on the sending
 * side to show why. So the golden test below asserts every byte of an
 * encoded frame against literals, and a change to field order, width,
 * offset or endianness fails here rather than at the switch.
 */

#include "../libcnuasdev/cnuaslink_frame.h"
#include "../libcnuasdev/cnuasdev.h"

#include <stdio.h>
#include <string.h>

static int failures;

static void check(int cond, const char *what)
{
	if (cond) {
		printf("  ok   %s\n", what);
	} else {
		printf("  FAIL %s\n", what);
		failures++;
	}
}

static void check_status(long got, long want, const char *what)
{
	if (got == want) {
		printf("  ok   %s (status %ld)\n", what, got);
	} else {
		printf("  FAIL %s: got %ld want %ld\n", what, got, want);
		failures++;
	}
}

/*
 * Byte for byte expectation for a frame of type DATA from 0x0102 to
 * 0x0304 carrying the three bytes "abc". Every literal here is derived
 * from the layout diagram, not from the implementation, so an encoder
 * bug cannot make this test agree with it.
 */
static void test_golden_bytes(void)
{
	static const unsigned char want[] = {
		0x4C, 0x48,             /* magic 0x484C little endian */
		0x01,                   /* version */
		0x01,                   /* type = DATA */
		0x02, 0x01,             /* src 0x0102 little endian */
		0x04, 0x03,             /* dst 0x0304 little endian */
		0x03, 0x00, 0x00, 0x00, /* length = 3, payload only */
		'a', 'b', 'c',
	};
	unsigned char buf[64];
	long n;

	printf("golden wire bytes\n");
	memset(buf, 0xAA, sizeof(buf));
	n = cnuaslink_frame_encode(buf, sizeof(buf), CNUASLINK_TYPE_DATA,
	                           0x0102, 0x0304, "abc", 3);
	check_status(n, (long)sizeof(want), "encode returns total frame length");
	check(memcmp(buf, want, sizeof(want)) == 0,
	      "encoded bytes match the wire layout exactly");
	check(buf[sizeof(want)] == 0xAA, "encode writes no byte past the frame");

	/* The length field is the payload size, not the frame size. The
	 * switch enforces length + header == frame, so getting this
	 * backwards would drop every frame we send. */
	check(want[8] == 3 && sizeof(want) == 3 + CNUASLINK_HDR_SIZE,
	      "length field counts payload only");
}

static void test_roundtrip(void)
{
	unsigned char buf[CNUASLINK_HDR_SIZE + 260];
	unsigned char payload[260];
	struct cnuaslink_frame f;
	long n;
	int rc;
	unsigned i;

	printf("round trip\n");
	for (i = 0; i < sizeof(payload); i++)
		payload[i] = (unsigned char)(i * 7u + 1u);

	n = cnuaslink_frame_encode(buf, sizeof(buf),
	                           CNUASLINK_TYPE_COLLECTIVE_REDUCE,
	                           0x1234, CNUASLINK_GPU_BROADCAST,
	                           payload, sizeof(payload));
	check_status(n, (long)(CNUASLINK_HDR_SIZE + sizeof(payload)),
	             "encode a 260 byte payload");

	memset(&f, 0, sizeof(f));
	rc = cnuaslink_frame_decode(buf, (size_t)n, &f);
	check_status(rc, CNUASDEV_OK, "decode accepts it");
	check(f.version == CNUASLINK_VERSION, "version survives");
	check(f.type == CNUASLINK_TYPE_COLLECTIVE_REDUCE, "type survives");
	check(f.src_gpu == 0x1234, "src survives");
	check(f.dst_gpu == CNUASLINK_GPU_BROADCAST,
	      "broadcast is a legal destination");
	check(f.payload_len == sizeof(payload), "payload length survives");
	check(f.payload && memcmp(f.payload, payload, sizeof(payload)) == 0,
	      "payload bytes survive");
	/* Decode must not copy: a collective moving megabytes cannot
	 * afford a bounce buffer per frame. */
	check(f.payload == buf + CNUASLINK_HDR_SIZE,
	      "payload points into the caller buffer, no copy");
}

static void test_zero_payload(void)
{
	unsigned char buf[CNUASLINK_HDR_SIZE];
	struct cnuaslink_frame f;
	long n;
	int rc;

	printf("zero length payload\n");
	n = cnuaslink_frame_encode(buf, sizeof(buf), CNUASLINK_TYPE_DOORBELL,
	                           1, 2, NULL, 0);
	check_status(n, CNUASLINK_HDR_SIZE, "header only frame is legal");

	rc = cnuaslink_frame_decode(buf, (size_t)n, &f);
	check_status(rc, CNUASDEV_OK, "and decodes");
	check(f.payload_len == 0, "payload length is zero");
	check(f.payload == NULL, "payload pointer is NULL, not one past the end");
}

static void test_encode_rejections(void)
{
	unsigned char buf[64];

	printf("encode rejections\n");
	check_status(cnuaslink_frame_encode(NULL, sizeof(buf),
	                CNUASLINK_TYPE_DATA, 1, 2, "a", 1),
	             CNUASDEV_ERR_INVAL, "NULL buffer");
	check_status(cnuaslink_frame_encode(buf, sizeof(buf),
	                CNUASLINK_TYPE_DATA, 1, 2, NULL, 1),
	             CNUASDEV_ERR_INVAL, "NULL payload with nonzero length");
	check_status(cnuaslink_frame_encode(buf, sizeof(buf),
	                0x7F, 1, 2, "a", 1),
	             CNUASDEV_ERR_INVAL, "unknown frame type");
	check_status(cnuaslink_frame_encode(buf, sizeof(buf),
	                CNUASLINK_TYPE_DATA, CNUASLINK_GPU_INVALID, 2, "a", 1),
	             CNUASDEV_ERR_INVAL, "src of 0 is not a real sender");
	check_status(cnuaslink_frame_encode(buf, sizeof(buf),
	                CNUASLINK_TYPE_DATA, CNUASLINK_GPU_BROADCAST, 2, "a", 1),
	             CNUASDEV_ERR_INVAL, "src of broadcast would poison the FDB");
	check_status(cnuaslink_frame_encode(buf, sizeof(buf),
	                CNUASLINK_TYPE_DATA, 1, CNUASLINK_GPU_INVALID, "a", 1),
	             CNUASDEV_ERR_INVAL, "dst of 0 is unroutable for a data frame");
	/* The exception. driver/test/cnuasgpu_link_test.c has always sent
	 * discovery with dst 0, and the switch consumes rather than
	 * forwards it, so it has no destination to name. Refusing this
	 * would make the wrapper unable to build a frame the fabric
	 * already accepts. */
	check_status(cnuaslink_frame_encode(buf, sizeof(buf),
	                CNUASLINK_TYPE_DISCOVERY, 1, CNUASLINK_GPU_INVALID,
	                NULL, 0),
	             CNUASLINK_HDR_SIZE, "dst of 0 is legal for discovery");
	check_status(cnuaslink_frame_encode(buf, sizeof(buf),
	                CNUASLINK_TYPE_LINK_KEEPALIVE, 1, CNUASLINK_GPU_INVALID,
	                NULL, 0),
	             CNUASLINK_HDR_SIZE, "and for keepalive");
	check_status(cnuaslink_frame_encode(buf, sizeof(buf),
	                CNUASLINK_TYPE_DATA, 1, 2, "a",
	                CNUASLINK_MAX_PAYLOAD + 1),
	             CNUASDEV_ERR_INVAL, "payload over the fabric maximum");

	/* Capacity exactly one byte short, which is where an off by one
	 * in the bounds check would show. */
	check_status(cnuaslink_frame_encode(buf, CNUASLINK_HDR_SIZE + 3,
	                CNUASLINK_TYPE_DATA, 1, 2, "abcd", 4),
	             CNUASDEV_ERR_INVAL, "capacity one byte short");
	check_status(cnuaslink_frame_encode(buf, CNUASLINK_HDR_SIZE + 4,
	                CNUASLINK_TYPE_DATA, 1, 2, "abcd", 4),
	             (long)(CNUASLINK_HDR_SIZE + 4), "capacity exactly enough");
	check_status(cnuaslink_frame_encode(buf, CNUASLINK_HDR_SIZE - 1,
	                CNUASLINK_TYPE_DATA, 1, 2, NULL, 0),
	             CNUASDEV_ERR_INVAL, "capacity below the header size");
}

static void test_decode_rejections(void)
{
	unsigned char good[CNUASLINK_HDR_SIZE + 4];
	unsigned char bad[sizeof(good)];
	struct cnuaslink_frame f;
	long n;

	printf("decode rejections\n");
	n = cnuaslink_frame_encode(good, sizeof(good), CNUASLINK_TYPE_DATA,
	                           1, 2, "abcd", 4);
	check_status(n, (long)sizeof(good), "baseline frame encodes");

	check_status(cnuaslink_frame_decode(NULL, sizeof(good), &f),
	             CNUASDEV_ERR_INVAL, "NULL buffer");
	check_status(cnuaslink_frame_decode(good, sizeof(good), NULL),
	             CNUASDEV_ERR_INVAL, "NULL output");
	check_status(cnuaslink_frame_decode(good, CNUASLINK_HDR_SIZE - 1, &f),
	             CNUASDEV_ERR_IO, "runt shorter than the header");

	memcpy(bad, good, sizeof(good));
	bad[0] ^= 0xFF;
	check_status(cnuaslink_frame_decode(bad, sizeof(bad), &f),
	             CNUASDEV_ERR_IO, "wrong magic");

	memcpy(bad, good, sizeof(good));
	bad[2] = 0x02;
	check_status(cnuaslink_frame_decode(bad, sizeof(bad), &f),
	             CNUASDEV_ERR_UNSUPPORTED, "future version is unsupported, not corrupt");

	memcpy(bad, good, sizeof(good));
	bad[3] = 0x42;
	check_status(cnuaslink_frame_decode(bad, sizeof(bad), &f),
	             CNUASDEV_ERR_UNSUPPORTED, "unknown type");

	/* Declared length larger than what arrived. This is the one that
	 * matters: believing it would hand the caller a payload pointer
	 * and length running off the end of the receive buffer. */
	memcpy(bad, good, sizeof(good));
	bad[8] = 0xFF;
	bad[9] = 0xFF;
	check_status(cnuaslink_frame_decode(bad, sizeof(bad), &f),
	             CNUASDEV_ERR_IO, "length longer than the buffer");

	memcpy(bad, good, sizeof(good));
	bad[8] = 0x00; /* claims 0 payload, but 4 bytes followed */
	check_status(cnuaslink_frame_decode(bad, sizeof(bad), &f),
	             CNUASDEV_ERR_IO, "trailing bytes the switch would reject");

	memcpy(bad, good, sizeof(good));
	bad[8] = 0xFF; bad[9] = 0xFF; bad[10] = 0xFF; bad[11] = 0xFF;
	check_status(cnuaslink_frame_decode(bad, sizeof(bad), &f),
	             CNUASDEV_ERR_IO, "length of 0xFFFFFFFF does not wrap the check");

	memcpy(bad, good, sizeof(good));
	bad[4] = 0x00; bad[5] = 0x00;
	check_status(cnuaslink_frame_decode(bad, sizeof(bad), &f),
	             CNUASDEV_ERR_IO, "src of 0 on the wire");

	memcpy(bad, good, sizeof(good));
	bad[6] = 0x00; bad[7] = 0x00;
	check_status(cnuaslink_frame_decode(bad, sizeof(bad), &f),
	             CNUASDEV_ERR_IO, "dst of 0 on the wire for a data frame");

	memcpy(bad, good, sizeof(good));
	bad[3] = CNUASLINK_TYPE_DISCOVERY;
	bad[6] = 0x00; bad[7] = 0x00;
	check_status(cnuaslink_frame_decode(bad, sizeof(bad), &f),
	             CNUASDEV_OK, "but accepted for discovery");
}

static void test_type_names(void)
{
	printf("type names\n");
	check(strcmp(cnuaslink_frame_type_str(CNUASLINK_TYPE_DATA), "data") == 0,
	      "data");
	check(strcmp(cnuaslink_frame_type_str(CNUASLINK_TYPE_DISCOVERY),
	             "discovery") == 0, "discovery");
	check(cnuaslink_frame_type_str(0xEE) != NULL,
	      "unknown type still returns a printable string");
}

int main(void)
{
	printf("CnuasLink frame smoke test\n\n");

	test_golden_bytes();
	test_roundtrip();
	test_zero_payload();
	test_encode_rejections();
	test_decode_rejections();
	test_type_names();

	printf("\n%s (%d failure(s))\n", failures ? "FAILED" : "PASSED", failures);
	return failures ? 1 : 0;
}
