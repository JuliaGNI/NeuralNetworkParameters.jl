# Shared allocation-measurement helpers for the test suite.
#
# A single `@allocated` reading can pick up a one-off runtime or GC allocation. Taking the minimum
# of `n` warm readings absorbs isolated spikes while still catching any deterministic allocation in
# the code under test.

function min_allocated(n::Int, f::F, args...; kw...) where {F}
    n >= 1 || throw(ArgumentError("min_allocated requires n >= 1, got $n"))
    f(args...; kw...)
    bytes = typemax(Int)
    for _ in 1:n
        bytes = min(bytes, @allocated f(args...; kw...))
    end
    return bytes
end
min_allocated(f::F, args...; kw...) where {F} = min_allocated(5, f, args...; kw...)

# Compare two non-zero allocation readings under an inclusive byte tolerance rather than exact
# equality, which breaks under platform allocation quantisation (e.g. 16 B on Windows).
function n_independent(a::Real, b::Real; tolerance = 64)
    tolerance isa Real && !(tolerance isa Bool) && isfinite(tolerance) && tolerance >= 0 ||
        throw(ArgumentError("n_independent requires finite tolerance >= 0, got $tolerance"))
    return abs(big(a) - big(b)) <= tolerance
end
