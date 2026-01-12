"""Tests for custom omega parameter in NTT/INTT."""

import pytest
import galois

# Goldilocks prime
GOLDILOCKS_PRIME = 2**64 - 2**32 + 1

# Precomputed roots from C++ (powers of 2)
# W[i] is a primitive 2^(32-i)-th root of unity
W = [
    1,                        # W[0]  = 1
    18446744069414584320,     # W[1]  = -1 (2^32-th root)
    281474976710656,          # W[2]  = 2^48 (4th root)
    16777216,                 # W[3]  = 2^24 (8th root)
    4096,                     # W[4]  = 2^12 (16th root)
    64,                       # W[5]  = 2^6  (32nd root)
    8,                        # W[6]  = 2^3  (64th root)
    2198989700608,            # W[7]
    4404853092538523347,      # W[8]
    6434636298004421797,      # W[9]
]

GF = galois.GF(GOLDILOCKS_PRIME)


def test_intt_with_default_omega():
    """INTT with default omega should work as before."""
    x = GF([1, 2, 3, 4])
    X = galois.ntt(x)
    x_recovered = galois.intt(X)
    assert (x == x_recovered).all()


def test_ntt_intt_roundtrip_custom_omega():
    """NTT/INTT roundtrip with custom omega."""
    n = 4
    omega = W[2]  # 4th root of unity
    omega_inv = pow(omega, GOLDILOCKS_PRIME - 2, GOLDILOCKS_PRIME)

    x = GF([1, 2, 3, 4])
    X = galois.ntt(x, omega=omega)
    x_recovered = galois.intt(X, omega=omega_inv)
    assert (x == x_recovered).all()


def test_ntt_intt_roundtrip_size_8():
    """NTT/INTT roundtrip with custom omega for size 8."""
    n = 8
    omega = W[3]  # 8th root of unity
    omega_inv = pow(omega, GOLDILOCKS_PRIME - 2, GOLDILOCKS_PRIME)

    x = GF([1, 2, 3, 4, 5, 6, 7, 8])
    X = galois.ntt(x, omega=omega)
    x_recovered = galois.intt(X, omega=omega_inv)
    assert (x == x_recovered).all()


def test_custom_omega_produces_different_output():
    """Custom omega should produce different intermediate values."""
    x = GF([1, 2, 3, 4, 5, 6, 7, 8])

    # Default omega
    X_default = galois.ntt(x)

    # Custom omega (different root)
    omega_custom = W[3]
    X_custom = galois.ntt(x, omega=omega_custom)

    # Results should differ (galois uses a different primitive root)
    # The key test is that custom omega is actually used
    assert not (X_default == X_custom).all()


def test_intt_matches_manual_cooley_tukey():
    """INTT with custom omega should match manual Cooley-Tukey."""
    def manual_intt(values, n, w_inv):
        """Reference implementation matching C++ FRI."""
        p = GOLDILOCKS_PRIME
        result = list(values)

        # Bit-reversal permutation
        log_n = n.bit_length() - 1
        for i in range(n):
            j = int('{:0{width}b}'.format(i, width=log_n)[::-1], 2)
            if i < j:
                result[i], result[j] = result[j], result[i]

        # Cooley-Tukey
        m = 2
        while m <= n:
            wm = pow(w_inv, n // m, p)
            for k in range(0, n, m):
                w = 1
                for j in range(m // 2):
                    t = (result[k + j + m // 2] * w) % p
                    u = result[k + j]
                    result[k + j] = (u + t) % p
                    result[k + j + m // 2] = (u - t) % p
                    w = (w * wm) % p
            m *= 2

        # Scale by 1/n
        n_inv = pow(n, p - 2, p)
        return [(x * n_inv) % p for x in result]

    n = 8
    omega = W[3]  # 8th root
    omega_inv = pow(omega, GOLDILOCKS_PRIME - 2, GOLDILOCKS_PRIME)

    # Test data
    data = [1, 2, 3, 4, 5, 6, 7, 8]

    # Manual reference
    expected = manual_intt(data, n, omega_inv)

    # Galois with custom omega
    result = galois.intt(GF(data), omega=omega_inv)
    actual = [int(x) for x in result]

    assert actual == expected, f"Expected {expected}, got {actual}"


def test_ntt_with_small_prime():
    """Test NTT with custom omega on smaller prime field."""
    # Use modulus 17 which has primitive roots
    GF17 = galois.GF(17)

    # 4th root of unity in GF(17): need omega^4 = 1
    # In GF(17), primitive root is 3, so omega = 3^4 = 13 (since (17-1)/4 = 4)
    omega = 13  # 13^4 = 28561 = 1680*17 + 1 = 1 (mod 17)
    omega_inv = pow(omega, 17 - 2, 17)  # = 4

    x = GF17([1, 2, 3, 4])
    X = galois.ntt(x, omega=omega)
    x_recovered = galois.intt(X, omega=omega_inv)

    assert (x == x_recovered).all()
