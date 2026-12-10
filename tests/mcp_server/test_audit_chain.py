import unittest

from helpers import make_config  # noqa: E402
from mcp_server.audit import GENESIS_HASH, AuditLog, verify_entries  # noqa: E402
from mcp_server.server import ArchServer  # noqa: E402


class AuditChainTest(unittest.TestCase):
    def test_hash_chain_on_1000_records(self):
        log = AuditLog()
        for index in range(1000):
            log.append("draft_adr", {"index": index, "payload": f"record-{index}"})
        self.assertEqual(len(log), 1000)
        entries = log.entries()
        self.assertEqual(entries[0].seq, 0)
        self.assertEqual(entries[0].prev_hash, GENESIS_HASH)
        for previous, current in zip(entries, entries[1:]):
            self.assertEqual(current.prev_hash, previous.entry_hash)
        ok, reason = log.verify()
        self.assertTrue(ok, reason)

    def test_tampered_payload_is_detected(self):
        log = AuditLog()
        for index in range(10):
            log.append("check_architecture_constraint", {"index": index})
        entries = log.entries()
        entries[4].payload_sha256 = "f" * 64
        ok, reason = verify_entries(entries)
        self.assertFalse(ok)
        self.assertIn("seq=4", reason)

    def test_removed_record_is_detected(self):
        log = AuditLog()
        for index in range(5):
            log.append("decide_next_step", {"index": index})
        entries = log.entries()
        del entries[2]
        ok, reason = verify_entries(entries)
        self.assertFalse(ok)

    def test_server_responses_advance_audit_sequence(self):
        server = ArchServer(make_config())
        first = server.call_tool(
            "draft_adr",
            {
                "adr_dir": "docs/adr",
                "title": "Аудит цепочки тест",
                "context_text": "Достаточно длинный контекст для проверки аудита.",
            },
        )
        second = server.call_tool(
            "check_architecture_constraint", {"constraints_ref": "CONSTRAINTS.yaml", "diff": "+ x"}
        )
        self.assertEqual(first.payload["provenance"]["audit_seq"], 0)
        self.assertEqual(second.payload["provenance"]["audit_seq"], 1)
        ok, reason = server.audit.verify()
        self.assertTrue(ok, reason)


if __name__ == "__main__":
    unittest.main()
