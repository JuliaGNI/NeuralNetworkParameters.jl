@doc raw"""
    flatten(ps)
    flatten(T, ps)

Copy every number of `ps` into one flat `Vector`, and return it together with the
[`ParameterLayout`](@ref) needed to put it back.

Without `T` the element type is [`parameter_eltype`](@ref)`(ps)`, i.e. the parameters' own — a
`Float32` network flattens to a `Vector{Float32}`.

# Examples

```jldoctest
using NeuralNetworkParameters

ps = NetworkParameters((L1 = (W = [1.0 2.0], b = [3.0]),))
v, layout = flatten(ps)
v

# output

3-element Vector{Float64}:
 1.0
 2.0
 3.0
```

[`unflatten`](@ref) is its inverse:

```jldoctest
using NeuralNetworkParameters

ps = NetworkParameters((L1 = (W = [1.0 2.0], b = [3.0]),))
v, layout = flatten(ps)
unflatten(layout, v) == ps

# output

true
```

# Implementation

The copy is a `copyto!` per leaf over a known range, so it runs at memory bandwidth and works
unchanged for GPU arrays — no element is ever indexed individually.

Copying rather than viewing is deliberate. A flat vector of views could not carry a different element
type from the parameters, and that is exactly what differentiating through the flat form needs: the
`unflatten` on the forward pass of `ForwardDiff` has to produce `Dual`-valued parameters over a
`Dual`-valued vector. See [`flatten!`](@ref) for the allocation-free form used in inner loops.
"""
flatten(ps) = flatten(parameter_eltype(ps), ps)

function flatten(::Type{T}, ps) where {T}
    layout = parameterlayout(ps)
    T === Union{} && !isempty(parameterrange(layout)) && _no_element_type_error()
    v = Vector{T}(undef, length(layout))
    flatten!(v, ps, layout)
    v, layout
end

# `parameter_eltype` reports `Union{}` for a set with no numeric leaf, and an empty set flattens to
# a `Vector{Union{}}` quite legitimately. If the layout did find numbers, though, the set holds a leaf
# whose storage `parameter_eltype` never reached — one that keeps it behind a non-array interface and
# has no `parameter_eltype` of its own. A `Vector{Union{}}` would fail on the first `copyto!` instead
# of naming the missing method.
@noinline function _no_element_type_error()
    throw(ArgumentError(string(
        "the leaves of these parameters have the element type `Union{}`, so there is no element type to ",
        "flatten into — yet the layout found numbers to copy.\n",
        "A leaf that keeps its numbers behind an interface that is not an array's has to say what ",
        "they are:\n",
        "    NeuralNetworkParameters.parameter_eltype(x::MyLeaf) = parameter_eltype(freeparameters(x))\n",
        "Alternatively, name the element type at the call: `flatten(T, ps)`.")))
end

"""
    flatten!(v, ps, [layout])

Write the numbers of `ps` into the existing vector `v`, and return `v`.

Allocation-free when the `layout` is supplied, which is the point: an optimizer that flattens its
parameters once per step, or twice per inner product, should not allocate a fresh vector each time.

```julia
v, layout = flatten(ps)          # once
flatten!(v, ps, layout)          # per iteration, zero allocations
```
"""
flatten!(v::AbstractVector, ps) = flatten!(v, ps, parameterlayout(ps))

function flatten!(v::AbstractVector, ps, layout::ParameterLayout)
    length(v) == length(layout) ||
        throw(DimensionMismatch(string(
            "flat vector has length ", length(v), ", layout needs ",
            length(layout))))
    _check_layout_keys(ps, layout)
    _flatten!(v, ps, layout)
    v
end

# The branch kinds, keys, and `Tuple` widths of `ps` against those of the layout at every branch,
# before the first write, so that a mismatch writes nothing. Dispatch compares them, so at run time
# this walk only reads the storage of each wrapped leaf. A mismatch names the set and the layout,
# which are arguments 2 and 3 of `flatten!` and arguments 1 and 2 of `unflatten!`.
@inline _check_layout_keys(ps::NetworkParameters, l::ParametersLayout) = _check_layout_keys(
    params(ps), l.inner)
@inline function _check_layout_keys(ps::NamedTuple{Keys}, l::NestedLayout{Keys}) where {Keys}
    _unrolled_foreach(_check_layout_keys, ps, l.children)
end
@inline function _check_layout_keys(
        ps::NTuple{N, Any}, l::TupleLayout{<:NTuple{N, Any}}) where {N}
    _unrolled_foreach(_check_layout_keys, ps, l.children)
end
@inline _check_layout_keys(x, l::WrappedLayout) = _check_layout_keys(freeparameters(x), l.inner)
@inline _check_layout_keys(::Union{AbstractArray, Number}, ::LeafLayout) = nothing

@noinline _check_layout_keys(ps::NamedTuple, l::NestedLayout) = throw(ArgumentError(string(
    "the keys of the set, ", keys(ps), ", differ from the keys of the layout, ", keys(l.children))))
@noinline _check_layout_keys(ps::Tuple, l::TupleLayout) = throw(ArgumentError(string(
    "a branch of the set has width ", length(ps), " where the layout has width ", length(l.children))))
@noinline function _check_layout_keys(x, l::ParameterLayout)
    throw(ArgumentError(string(
        "a branch of the set has kind ", nameof(typeof(x)),
        " where the layout has kind ", nameof(typeof(l)))))
end

@inline _flatten!(v, ps::NetworkParameters, l::ParametersLayout) = _flatten!(v, params(ps), l.inner)
@inline _flatten!(v, ps::NamedTuple, l::NestedLayout) = _unrolled_foreach(
    Base.Fix1(_flatten!, v), ps, l.children)
@inline _flatten!(v, ps::Tuple, l::TupleLayout) = _unrolled_foreach(
    Base.Fix1(_flatten!, v), ps, l.children)
@inline _flatten!(v, x, l::WrappedLayout) = _flatten!(v, freeparameters(x), l.inner)

@inline function _flatten!(v, x, l::LeafLayout)
    _copy_out!(v, first(l.range), x, length(l.range))
    nothing
end

@inline _copy_out!(v, doffs::Int, x::AbstractArray, n::Int) = (
    copyto!(v, doffs, x, firstindex(x), n); nothing)
@inline _copy_out!(v, doffs::Int, x::Number, ::Int) = (v[doffs] = x; nothing)

# The three branch cases of `unflatten` below serve a vector and a Jacobian alike, since they read no
# entry; only the leaf cases differ. A leaf takes its own stretch of a vector and is rebuilt, and takes
# the corresponding *rows* of a Jacobian and is not.
@doc raw"""
    unflatten(layout, v)

Rebuild the parameter set that `layout` describes from the flat vector `v`.

`v` may have a different element type from the parameters the layout was built from — that is what
makes the flat form usable for derivatives:

```julia
g = ForwardDiff.gradient(w -> loss(unflatten(layout, w)), v)
unflatten(layout, g)     # the gradient, in the shape of the parameters
```

# Examples

```jldoctest
using NeuralNetworkParameters

ps = NetworkParameters((L1 = (W = [1.0 2.0], b = [3.0]),))
v, layout = flatten(ps)
unflatten(layout, [10.0, 20.0, 30.0]).L1.W

# output

1×2 Matrix{Float64}:
 10.0  20.0
```

# Implementation

Each leaf is *copied* out of `v` rather than viewed into it, so the leaves are ordinary arrays and
cannot alias each other or the flat vector.
"""
@inline unflatten(l::ParametersLayout, data::AbstractVecOrMat) = NetworkParameters(
    unflatten(l.inner, data))
@inline unflatten(l::NestedLayout, data::AbstractVecOrMat) = NamedTuple{keys(l.children)}(_unrolled_map(
    Base.Fix2(unflatten, data), l.children))
@inline unflatten(l::TupleLayout, data::AbstractVecOrMat) = _unrolled_map(
    Base.Fix2(unflatten, data), l.children)

@inline unflatten(l::WrappedLayout, v::AbstractVector) = rebuild(l.prototype, unflatten(l.inner, v))
@inline unflatten(l::LeafLayout, v::AbstractVector) = _reshape_leaf(v[l.range], l.size)

@inline _reshape_leaf(data::AbstractVector, ::Tuple{}) = data[begin]
@inline _reshape_leaf(data::AbstractVector, size::Tuple) = reshape(data, size...)

@doc raw"""
    unflatten(layout, J::AbstractMatrix)

Split the rows of `J` into the shape of the parameter set — for a Jacobian taken with respect to the
flat vector, so that the block belonging to each parameter can be read off.

Each leaf becomes the ``n_\mathrm{leaf} \times \mathrm{size}(J, 2)`` row block it occupies. The leaves
are *not* rebuilt: a block of a Jacobian is not a parameter, so there is nothing to rebuild it into.
"""
@inline unflatten(l::WrappedLayout, J::AbstractMatrix) = unflatten(l.inner, J)
@inline unflatten(l::LeafLayout, J::AbstractMatrix) = J[l.range, :]

"""
    unflatten!(ps, layout, v)

Write the numbers of `v` into the leaves of the existing `ps`, and return `ps`.

Allocation-free on the same terms as [`flatten!`](@ref), whose counterpart it is. The write goes through
[`freeparameters`](@ref), so only the storage of a structured leaf is touched — a `SymmetricMatrix`
has its `n(n+1)/2` numbers replaced and stays symmetric.

Requires mutable leaves; a parameter set with a scalar leaf has to use the out-of-place
[`unflatten`](@ref).
"""
function unflatten!(ps, layout::ParameterLayout, v::AbstractVector)
    length(v) == length(layout) ||
        throw(DimensionMismatch(string(
            "flat vector has length ", length(v), ", layout needs ",
            length(layout))))
    _check_layout_keys(ps, layout)
    _unflatten!(ps, layout, v)
    ps
end

@inline _unflatten!(ps::NetworkParameters, l::ParametersLayout, v) = _unflatten!(params(ps), l.inner, v)
@inline _unflatten!(ps::NamedTuple, l::NestedLayout, v) = _unrolled_foreach(
    Base.Fix1(_unflatten_from!, v), ps, l.children)
@inline _unflatten!(ps::Tuple, l::TupleLayout, v) = _unrolled_foreach(
    Base.Fix1(_unflatten_from!, v), ps, l.children)
@inline _unflatten_from!(v, x, l) = _unflatten!(x, l, v)
@inline _unflatten!(x, l::WrappedLayout, v) = _unflatten!(freeparameters(x), l.inner, v)

@inline function _unflatten!(x::AbstractArray, l::LeafLayout, v)
    copyto!(x, firstindex(x), v, first(l.range), length(l.range))
    nothing
end

function _unflatten!(x::Number, ::LeafLayout, _)
    throw(ArgumentError(string("cannot write into the immutable leaf `", x,
        "`; use the out-of-place `unflatten` for a parameter set with scalar leaves")))
end
