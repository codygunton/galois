"""
Test demonstrating arithmetic on arrays of cubic extension field elements.

FF3 is a cubic extension field (degree 3) over a base prime field FF.
For example, GF(5^3) is a cubic extension of GF(5).
"""

import numpy as np
import pytest

import galois


class TestCubicExtensionArithmetic:
    """Demonstrates the simplest way to do arithmetic on cubic extension field arrays."""

    def test_basic_arithmetic(self):
        """Basic +, -, *, / operations on arrays of GF(p^3) elements."""
        # Create a cubic extension field: GF(5^3) has 125 elements
        FF3 = galois.GF(5**3)

        # Create arrays of field elements (like numpy arrays, but over a finite field)
        a = FF3([1, 10, 50, 100])
        b = FF3([2, 20, 25, 80])

        # All standard arithmetic operations work element-wise
        c = a + b  # Addition
        d = a - b  # Subtraction
        e = a * b  # Multiplication
        f = a / b  # Division (b elements must be non-zero)

        # Verify results are in the field
        assert c.dtype == FF3.dtypes[0]
        assert all(0 <= int(x) < FF3.order for x in c)

        # Verify field properties
        assert FF3.characteristic == 5  # Base prime
        assert FF3.degree == 3  # Extension degree
        assert FF3.order == 125  # Total elements = 5^3

    def test_field_axioms(self):
        """Verify the field axioms hold for cubic extension arithmetic."""
        FF3 = galois.GF(7**3)  # GF(343)

        a = FF3([1, 50, 100])
        b = FF3([10, 60, 200])
        c = FF3([5, 70, 300])

        # Commutativity
        assert np.array_equal(a + b, b + a)
        assert np.array_equal(a * b, b * a)

        # Associativity
        assert np.array_equal((a + b) + c, a + (b + c))
        assert np.array_equal((a * b) * c, a * (b * c))

        # Distributivity
        assert np.array_equal(a * (b + c), a * b + a * c)

        # Identity elements
        zero = FF3.Zeros(3)
        one = FF3.Ones(3)
        assert np.array_equal(a + zero, a)
        assert np.array_equal(a * one, a)

        # Inverses
        assert np.array_equal(a + (-a), zero)
        nonzero = FF3([1, 50, 100])  # All non-zero
        assert np.array_equal(nonzero * (nonzero**-1), one)

    def test_vector_representation(self):
        """Elements of GF(p^3) can be viewed as 3-element vectors over GF(p)."""
        FF = galois.GF(5)  # Base field
        FF3 = galois.GF(5**3)  # Cubic extension

        # A single element of GF(5^3) corresponds to a polynomial of degree < 3 over GF(5)
        # which can be represented as a 3-element vector
        element = FF3(42)
        vec = element.vector()  # Returns a length-3 array over GF(5)

        assert len(vec) == 3
        assert vec.dtype == FF.dtypes[0]

        # Convert back from vector to extension field element
        reconstructed = FF3.Vector(vec)
        assert reconstructed == element

    def test_polynomial_representation(self):
        """Extension field elements can be displayed as polynomials."""
        FF3 = galois.GF(3**3)

        a = FF3([5, 10, 20])

        # Show elements as polynomials in α (the primitive element)
        FF3.repr("poly")
        poly_str = repr(a)
        assert "α" in poly_str or "x" in poly_str.lower()

        # Reset to integer representation
        FF3.repr("int")

    def test_matrix_operations(self):
        """NumPy linear algebra operations work on extension field matrices."""
        FF3 = galois.GF(2**3)  # GF(8)

        # Create a random invertible matrix
        np.random.seed(42)
        A = FF3.Random((3, 3))

        # Matrix multiplication
        B = FF3.Random((3, 3))
        C = A @ B

        # If A is invertible, we can compute its inverse
        if np.linalg.matrix_rank(A) == 3:
            A_inv = np.linalg.inv(A)
            identity = A @ A_inv
            assert np.array_equal(identity, FF3.Identity(3))

    def test_primitive_element_generates_multiplicative_group(self):
        """The primitive element generates all non-zero elements."""
        FF3 = galois.GF(5**3)

        alpha = FF3.primitive_element

        # α^k for k = 0, 1, ..., order-2 gives all non-zero elements
        powers = alpha ** np.arange(FF3.order - 1)
        assert len(np.unique(powers)) == FF3.order - 1
