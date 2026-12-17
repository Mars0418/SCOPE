"""Conservative Slurm node bounds, including partition/exclusion requests.

This only interprets scheduler metadata. It never edits jobs or weakens the
caller policy that every possible pending-job node must be gpu03/gpu07.
"""


def resolve_node_scope(fields, expand, partition_nodes):
    def nodes(value):
        return set(expand(value)) if value not in [None, '', '(null)', '(none)'] else set()

    required = nodes(fields.get('ReqNodeList'))
    excluded = nodes(fields.get('ExcNodeList'))
    names = [n for n in fields.get('Partition', '').split(',') if n not in ['', '(null)']]
    scopes = [set(partition_nodes(name)) for name in names]
    universe = set().union(*scopes) if scopes else set()
    possible = universe - excluded
    maximum_text = fields.get('NumNodes', '').split('-')[-1]
    maximum = int(maximum_text) if maximum_text.isdigit() and int(maximum_text) > 0 else None
    basis = 'partition_minus_exclusions'
    error = None
    if not scopes or any(not scope for scope in scopes):
        possible = set(); error = 'partition_node_scope_unavailable'
    elif not required <= possible:
        possible = set(); error = 'required_nodes_outside_partition_or_excluded'
    elif required and maximum is not None and maximum < len(required):
        possible = set(); error = 'maximum_node_count_below_required_list'
    elif required and maximum == len(required):
        # --nodelist is a required list and may otherwise be supplemented.
        possible = required; basis = 'complete_explicit_required_list'
    elif required:
        basis = 'partition_minus_exclusions_with_required_subset'
    return dict(request=sorted(possible), request_basis=basis, node_scope_error=error,
                explicit_request_nodes=sorted(required), excluded_nodes=sorted(excluded),
                partition_nodes=sorted(universe), maximum_requested_nodes=maximum)
