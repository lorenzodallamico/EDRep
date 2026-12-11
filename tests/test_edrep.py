import warnings
import numpy as np
import pytest
from scipy.sparse import csr_matrix, diags

import EDRep
import EDRep.EDRep as core
import EDRep.node_embedding as ne
from EDRep import CreateEmbedding, NodeEmbedding, computeZest


def random_P(n, p, rng, rect_m=None):
    m = rect_m or n
    A = csr_matrix((rng.random((n, m)) < p).astype(float))
    if rect_m is None:
        A = A + A.T + diags(np.ones(n))
    else:
        A = A + csr_matrix((np.ones(n), (np.arange(n), np.arange(n) % m)), shape=(n, m))
    return diags(1 / (A @ np.ones(m))) @ A


def explicit_sum_partials(Pv):
    """(Pv[0] + Pv[1]Pv[0] + Pv[2]Pv[1]Pv[0] + ...)/len(Pv), as documented."""
    cum = Pv[0].toarray(); S = cum.copy()
    for M in Pv[1:]:
        cum = M.toarray() @ cum; S += cum
    return S / len(Pv)


def sbm(n, q, c_in, c_out, rng):
    z = np.repeat(np.arange(q), n // q)
    p = np.where(z[:, None] == z[None, :], c_in, c_out) / n
    M = np.triu(rng.random((n, n)) < p, 1)
    return csr_matrix((M + M.T).astype(float)), z


def accuracy(X, z):
    from sklearn.cluster import KMeans
    from sklearn.metrics import normalized_mutual_info_score as nmi
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    return nmi(z, KMeans(len(np.unique(z)), n_init=10, random_state=0).fit_predict(Xn))


# ------------------------------------------------------------ gradient terms

@pytest.fixture
def setup():
    rng = np.random.default_rng(0)
    n, d = 40, 6
    Pv = [random_P(n, .1, rng) for _ in range(5)]
    X = rng.normal(size=(n, d))
    return Pv, X, rng


def test_sum_partials_U_term(setup):
    Pv, X, _ = setup
    U, _ = core._computeUsum(Pv, X, X)
    np.testing.assert_allclose(U, explicit_sum_partials(Pv) @ X, atol=1e-12)


def test_sum_partials_Ut_term(setup):
    """Gradient of -sum_ij P_ij x_i.y_j wrt Y needs P^T X, for time-varying Pv too."""
    Pv, X, _ = setup
    _, Ut = core._computeUsum(Pv, X, X)
    np.testing.assert_allclose(Ut, explicit_sum_partials(Pv).T @ X, atol=1e-12)


def test_sum_partials_Ut_term_equal_matrices(setup):
    Pv, X, _ = setup
    _, Ut = core._computeUsum([Pv[0]] * 4, X, X)
    np.testing.assert_allclose(Ut, explicit_sum_partials([Pv[0]] * 4).T @ X, atol=1e-12)


def test_prod_terms(setup):
    Pv, X, _ = setup
    P = np.linalg.multi_dot([M.toarray() for M in Pv[::-1]])   # Pv[-1] ... Pv[0]
    U, Ut = core._computeUprod(Pv, X, X)
    np.testing.assert_allclose(U, P @ X, atol=1e-12)
    np.testing.assert_allclose(Ut, P.T @ X, atol=1e-12)


def test_sum_partials_equals_explicit_matrix_embedding(setup):
    """Same seed: sum_partials on [P]*w must give the same embedding as the explicit sum."""
    Pv, _, _ = setup
    P = Pv[0]
    np.random.seed(1); X1 = CreateEmbedding([P] * 3, dim=8, n_epochs=10, sum_partials=True, verbose=False).X
    np.random.seed(1); X2 = CreateEmbedding([csr_matrix(explicit_sum_partials([P] * 3))], dim=8, n_epochs=10, verbose=False).X
    np.testing.assert_allclose(X1, X2, atol=1e-8)


# ------------------------------------------------------------ CreateEmbedding

def test_output_shapes_and_unit_norm(setup):
    Pv, _, _ = setup
    res = CreateEmbedding(Pv[:1], dim=8, n_epochs=5, verbose=False)
    assert res.X.shape == (40, 8) and np.isfinite(res.X).all()
    np.testing.assert_allclose(np.linalg.norm(res.X, axis=1), 1, atol=1e-8)
    np.testing.assert_array_equal(res.X, res.Y)


def test_rectangular_asymmetric():
    rng = np.random.default_rng(2)
    P = random_P(30, .2, rng, rect_m=50)
    res = CreateEmbedding([P], dim=4, n_epochs=5, verbose=False, sym=False)
    assert res.X.shape == (30, 4) and res.Y.shape == (50, 4)
    with pytest.raises(DeprecationWarning):
        CreateEmbedding([P], dim=4, n_epochs=5, verbose=False, sym=True)


def test_non_stochastic_warns(setup):
    Pv, _, _ = setup
    with pytest.warns(UserWarning, match='not a probability matrix'):
        CreateEmbedding([2 * Pv[0]], dim=4, n_epochs=2, verbose=False)


def test_kappa_gt_1(setup):
    Pv, _, _ = setup
    res = CreateEmbedding(Pv[:1], dim=8, n_epochs=5, k=3, verbose=False)
    assert np.isfinite(res.X).all() and len(np.unique(res.ℓ)) == 3


def test_seed_reproducible(setup):
    Pv, _, _ = setup
    np.random.seed(5); X1 = CreateEmbedding(Pv, dim=8, n_epochs=5, sum_partials=True, verbose=False).X
    np.random.seed(5); X2 = CreateEmbedding(Pv, dim=8, n_epochs=5, sum_partials=True, verbose=False).X
    np.testing.assert_array_equal(X1, X2)


def test_computeZest_accuracy():
    """Paper (Fig. 2): error |Z - Z_est|/n is small and decreases with kappa."""
    rng = np.random.default_rng(3)
    A, _ = sbm(1000, 4, 30, 2, rng)
    np.random.seed(0)
    X = NodeEmbedding(A, dim=16, n_epochs=20, walk_length=3, verbose=False).X
    idx = np.arange(200)
    Z = np.exp(X[idx] @ X.T).sum(1)
    err = {k: np.median(np.abs(Z - computeZest(X, idx, k=k).Zest) / len(X)) for k in [1, 4]}
    scale = np.median(Z / len(X))
    assert err[1] < 0.2 * scale          # single Gaussian: rough
    assert err[4] < 0.02 * scale         # mixture: accurate
    assert err[4] < err[1]


# ------------------------------------------------------------ NodeEmbedding

def test_node_embedding_runs_and_passes_eta(monkeypatch):
    seen = {}
    real = ne.CreateEmbedding
    monkeypatch.setattr(ne, 'CreateEmbedding', lambda *a, **kw: (seen.update(kw), real(*a, **kw))[1])
    A, _ = sbm(100, 2, 10, 1, np.random.default_rng(4))
    NodeEmbedding(A, dim=4, n_epochs=3, eta=0.3, verbose=False)
    assert seen['eta'] == 0.3


def test_node_embedding_isolated_node():
    A = csr_matrix(np.array([[0, 1, 1, 0], [1, 0, 1, 0], [1, 1, 0, 0], [0, 0, 0, 0.]]))
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        X = NodeEmbedding(A, dim=2, n_epochs=3, verbose=False).X
    assert np.isfinite(X).all()


def test_node_embedding_weighted_small_degrees(monkeypatch):
    """Degrees < 1 must still be normalized (P row-stochastic)."""
    seen = {}
    real = ne.CreateEmbedding
    monkeypatch.setattr(ne, 'CreateEmbedding', lambda Pv, **kw: (seen.update(P=Pv[0]), real(Pv, **kw))[1])
    rng = np.random.default_rng(5)
    W = rng.random((50, 50)) * (rng.random((50, 50)) < .2) * .02
    W = csr_matrix(W + W.T)
    assert (W @ np.ones(50)).max() < 1
    NodeEmbedding(W, dim=4, n_epochs=3, verbose=False)
    rows = seen['P'] @ np.ones(50)
    deg = W @ np.ones(50)
    np.testing.assert_allclose(rows[deg > 0], 1, atol=1e-12)


def test_node_embedding_negative_weights_rejected():
    with pytest.raises(DeprecationWarning):
        NodeEmbedding(csr_matrix(np.array([[0, -1.], [-1, 0]])), dim=2, verbose=False)


def test_node_embedding_recovers_communities():
    A, z = sbm(1000, 4, 25, 2, np.random.default_rng(6))
    np.random.seed(0)
    X = NodeEmbedding(A, dim=16, n_epochs=30, walk_length=3, eta=1., verbose=False).X
    assert accuracy(X, z) > 0.8
