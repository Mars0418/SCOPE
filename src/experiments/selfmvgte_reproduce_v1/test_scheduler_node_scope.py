"""Policy-level cases: equivalent exclusions pass; broadened scopes fail."""
import unittest

from .scheduler_node_scope import resolve_node_scope


class NodeScopeTests(unittest.TestCase):
    def scope(self, required='(null)', excluded='(null)', count='1-1',
              partition='gpu', extra_nodes=()):
        partitions = {'gpu': [f'gpu{i:02d}' for i in range(1, 11)] + list(extra_nodes),
                      'cpu': ['cpu01']}
        return resolve_node_scope(dict(ReqNodeList=required, ExcNodeList=excluded,
            NumNodes=count, Partition=partition), lambda value: value.split(','),
            lambda name: partitions.get(name, []))

    def permitted(self, result):
        return bool(result['request']) and set(result['request']) <= {'gpu03', 'gpu07'}

    def excluded_others(self):
        return ','.join(f'gpu{i:02d}' for i in range(1, 11) if i not in [3, 7])

    def test_explicit_single_node(self):
        for node in ['gpu03','gpu07']:
            r = self.scope(required=node)
            self.assertEqual(r['request'], [node]); self.assertTrue(self.permitted(r))

    def test_exclusion_equivalent_allowlist(self):
        r = self.scope(excluded=self.excluded_others())
        self.assertEqual(r['request'], ['gpu03','gpu07'])
        self.assertEqual(r['explicit_request_nodes'], [])
        self.assertTrue(self.permitted(r))

    def test_new_partition_node_is_not_silently_allowed(self):
        r = self.scope(excluded=self.excluded_others(), extra_nodes=['gpu11'])
        self.assertIn('gpu11', r['request']); self.assertFalse(self.permitted(r))

    def test_unrestricted_partition_rejected(self):
        self.assertFalse(self.permitted(self.scope()))

    def test_required_node_can_be_supplemented(self):
        r = self.scope(required='gpu03', count='1-2')
        self.assertIn('gpu09', r['request']); self.assertFalse(self.permitted(r))

    def test_complete_two_node_request(self):
        self.assertTrue(self.permitted(self.scope(required='gpu03,gpu07', count='2-2')))

    def test_explicit_disallowed_node(self):
        self.assertFalse(self.permitted(self.scope(required='gpu09')))

    def test_multiple_partitions_union(self):
        r = self.scope(excluded=self.excluded_others(), partition='gpu,cpu')
        self.assertIn('cpu01', r['request']); self.assertFalse(self.permitted(r))

    def test_unknown_partition_fails_closed(self):
        self.assertFalse(self.permitted(self.scope(required='gpu03', partition='missing')))

    def test_one_unknown_partition_fails_closed(self):
        r = self.scope(excluded=self.excluded_others(), partition='gpu,missing')
        self.assertFalse(self.permitted(r))
        self.assertEqual(r['node_scope_error'], 'partition_node_scope_unavailable')

    def test_conflicting_required_and_excluded_fails_closed(self):
        r = self.scope(required='gpu03', excluded='gpu03')
        self.assertEqual(r['request'], []); self.assertIsNotNone(r['node_scope_error'])

    def test_too_many_required_nodes_fails_closed(self):
        self.assertFalse(self.permitted(self.scope(required='gpu03,gpu07', count='1-1')))

    def test_unknown_maximum_requires_conservative_partition_bound(self):
        self.assertFalse(self.permitted(self.scope(required='gpu03', count='UNLIMITED')))


if __name__ == '__main__':
    unittest.main()
