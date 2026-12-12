"""EXPERIMENT ONLY: rewrite zsyrk_LN/UN.jdf (PR #10 tip) so each read of A is gated per destination
rank (rank-local gate), instead of by all ranks that hold the consumer row/column."""
PRO = '''#include "parsec/data_dist/matrix/two_dim_rectangle_cyclic.h"
#include "parsec/data_dist/matrix/sym_two_dim_rectangle_cyclic.h"

/* EXPERIMENT ONLY (rank-local gate prototype, not part of PR #10): process grid of C */
static inline int rl_grid(const parsec_tiled_matrix_t *d, int rows)
{
    if( d->dtype & parsec_matrix_sym_block_cyclic_type ) {
        const parsec_matrix_sym_block_cyclic_t *s = (const parsec_matrix_sym_block_cyclic_t*)d;
        return rows ? s->grid.rows : s->grid.cols;
    }
    if( d->dtype & parsec_matrix_block_cyclic_type ) {
        const parsec_matrix_block_cyclic_t *s = (const parsec_matrix_block_cyclic_t*)d;
        return rows ? s->grid.rows : s->grid.cols;
    }
    return 1;
}

%}'''
GLOB = '''lookX  [type = "int" hidden=on default="dplasma_aux_getGEMMLookahead(descC)"]
/* Process grid of C: one gate per (tile, k, destination process row/column) */
PG  [type = "int" hidden=on default="rl_grid(descC, 1)"]
QG  [type = "int" hidden=on default="rl_grid(descC, 0)"]
'''


def gate_send(name, flow, ctl, idx, space, j_range, loc_gate, cons):
    return f'''/* Rank-local gate: one instance per (tile, k, destination j). It runs where the
 * consumers of destination j run and waits only for their step k-lookX, so the
 * send of A({idx},k) to one rank never waits for another rank's progress. */
zgemm_gate_{name}({idx}, k, j) [profile = off]
  {idx} = {space}
  k = lookX..(descA->nt-1)
  j = 0 .. %{{ return {j_range}-1; %}}

  : {loc_gate}

  CTL {ctl}   <- {ctl} zgemm({cons}, k-lookX)
  CTL ctls   -> ctls zgemm_send_{name}({idx}, k, j)

BODY
{{
    /* nothing */
}}
END

zgemm_send_{name}({idx}, k, j) [profile = off]
  {idx} = {space}
  k = 0..(descA->nt-1)
  j = 0 .. %{{ return {j_range}-1; %}}

  : descA({idx},k)

  READ  {flow}    <- descA({idx},k)
             -> {flow} zgemm({cons}, k)
  CTL ctls   <- (k >= lookX) ? ctls zgemm_gate_{name}({idx}, k, j)

BODY
{{
    /* nothing */
}}
END
'''


for f in ['LN', 'UN']:
    p = f'src/zsyrk_{f}.jdf'
    s = open(p).read()
    a = '#include "parsec/data_dist/matrix/matrix.h"\n\n%}'
    assert s.count(a) == 1
    s = s.replace(a, '#include "parsec/data_dist/matrix/matrix.h"\n' + PRO)
    a = 'lookX  [type = "int" hidden=on default="dplasma_aux_getGEMMLookahead(descC)"]\n'
    assert s.count(a) == 1
    s = s.replace(a, GLOB)
    s = s[:s.index('\nzgemm_in_data_A1(') + 1]
    if f == 'LN':   # zgemm(n, m, k) on C(m,n), m > n: A = A(m,k) along row m, B = A(n,k) along column n
        rep = [('READ  A    <- A zgemm_in_data_A0(m, k)', 'READ  A    <- A zgemm_send_A0(m, k, n % QG)'),
               ('READ  B    <- B zgemm_in_data_A1(n, k)', 'READ  B    <- B zgemm_send_A1(n, k, (m-n-1) % PG)'),
               ('ctla zgemm_in_data_A0(m, k+lookX)', 'ctla zgemm_gate_A0(m, k+lookX, n % QG)'),
               ('ctlb zgemm_in_data_A1(n, k+lookX)', 'ctlb zgemm_gate_A1(n, k+lookX, (m-n-1) % PG)')]
        s += gate_send('A0', 'A', 'ctla', 'm', '1..(descC->mt-1)', 'dplasma_imin(QG, m)',
                       'descC(m, j)', 'j..(m-1)..QG, m')
        s += '\n' + gate_send('A1', 'B', 'ctlb', 'n', '0..(descC->mt-2)', 'dplasma_imin(PG, descC->mt-1-n)',
                              'descC(n+1+j, n)', 'n, (n+1+j)..(descC->mt-1)..PG')
    else:           # zgemm(n, m, k) on C(n,m), m > n: A = A(n,k) along row n, B = A(m,k) along column m
        rep = [('READ  A    <- A zgemm_in_data_A0(n, k)', 'READ  A    <- A zgemm_send_A0(n, k, (m-n-1) % QG)'),
               ('READ  B    <- B zgemm_in_data_A1(m, k)', 'READ  B    <- B zgemm_send_A1(m, k, n % PG)'),
               ('ctla zgemm_in_data_A1(m, k+lookX)', 'ctla zgemm_gate_A1(m, k+lookX, n % PG)'),
               ('ctlb zgemm_in_data_A0(n, k+lookX)', 'ctlb zgemm_gate_A0(n, k+lookX, (m-n-1) % QG)')]
        s += gate_send('A0', 'A', 'ctlb', 'n', '0..(descC->mt-2)', 'dplasma_imin(QG, descC->mt-1-n)',
                       'descC(n, n+1+j)', 'n, (n+1+j)..(descC->mt-1)..QG')
        s += '\n' + gate_send('A1', 'B', 'ctla', 'm', '1..(descC->mt-1)', 'dplasma_imin(PG, m)',
                              'descC(j, m)', 'j..(m-1)..PG, m')
    for a, b in rep:
        assert s.count(a) == 1, (f, a)
        s = s.replace(a, b)
    open(p, 'w').write(s)
print("patched")

# zsyrk_wrapper.c sets the arena through a zsyrk_LN taskpool cast for all four variants, so their
# taskpool structs must keep the same layout: give LT/UT the same (unused) globals.
for f in ['LT', 'UT']:
    p = f'src/zsyrk_{f}.jdf'
    s = open(p).read()
    a = '#include "parsec/data_dist/matrix/matrix.h"\n\n%}'
    assert s.count(a) == 1
    s = s.replace(a, '#include "parsec/data_dist/matrix/matrix.h"\n' + PRO)
    a = 'lookX  [type = "int" hidden=on default="dplasma_aux_getGEMMLookahead(descC)"]\n'
    assert s.count(a) == 1
    s = s.replace(a, GLOB.replace('one gate per (tile, k, destination process row/column)',
                                  'unused here, keeps the taskpool layout of zsyrk_LN (see zsyrk_wrapper.c)'))
    open(p, 'w').write(s)
print("patched LT/UT")
