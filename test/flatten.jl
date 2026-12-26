using NeuralNetworkParameters
using Test

include("helpers/wrapper_types.jl")
include("helpers/allocations.jl")

@testset "round trip" begin
    for ps in (NetworkParameters((L1 = (W = [1.0 2.0], b = [3.0]), L2 = (W = [4.0;;],))),
        sample_parameters(),
        NetworkParameters((a = 1.5, b = Float64[], c = [2.0 3.0])),
        NetworkParameters((t = ([1.0, 2.0], [3.0]),)))
        v, layout = flatten(ps)
        @test length(v) == length(layout)
        @test unflatten(layout, v) == ps
    end
    # a bare NamedTuple stays a bare NamedTuple
    nt = (a = [1.0], b = [2.0])
    v, l = flatten(nt)
    @test unflatten(l, v) isa NamedTuple
    @test unflatten(l, v) == nt
end

@testset "leaf order is declaration order" begin
    v, _ = flatten(NetworkParameters((
        L1 = (W = [10.0 20.0], b = [30.0]), L2 = (W = [40.0],))))
    @test v == [10.0, 20.0, 30.0, 40.0]
    # column-major within a leaf
    v2, _ = flatten(NetworkParameters((W = [1.0 3.0; 2.0 4.0],)))
    @test v2 == [1.0, 2.0, 3.0, 4.0]
end

@testset "element type follows the parameters" begin
    @test eltype(first(flatten(NetworkParameters((a = Float32[1, 2],))))) === Float32
    @test eltype(first(flatten(NetworkParameters((a = [1.0],))))) === Float64
    # an explicit type is honoured
    @test eltype(first(flatten(Float32, NetworkParameters((a = [1.0],))))) === Float32
end

@testset "structured leaves keep their type and their metadata" begin
    ps = sample_parameters()
    v, layout = flatten(ps)
    @test v == [10.0, 20.0, 30.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    back = unflatten(layout, v)
    @test back.L2.S isa Sym
    @test back.L2.S.n == 2
    @test back.L3.G isa TwoBlock
    @test back.L3.G.A isa Sym
    @test back.L3.G.N == 3
end

@testset "unflatten is generic in the element type" begin
    ps = NetworkParameters((a = [1.0, 2.0],))
    _, layout = flatten(ps)
    @test eltype(unflatten(layout, Float32[1, 2]).a) === Float32
    @test unflatten(layout, [10, 20]).a == [10, 20]
end

@testset "leaves do not alias the flat vector" begin
    ps = NetworkParameters((a = [1.0, 2.0],))
    v, layout = flatten(ps)
    back = unflatten(layout, v)
    back.a[1] = 99.0
    @test v[1] == 1.0
end

@testset "in-place flatten! and unflatten!" begin
    ps = sample_parameters()
    v, layout = flatten(ps)
    buf = similar(v)
    @test flatten!(buf, ps, layout) === buf
    @test buf == v

    dest = unflatten(layout, zero(v))
    @test unflatten!(dest, layout, v) === dest
    @test dest.L1.W == ps.L1.W
    @test dest.L2.S.S == ps.L2.S.S
    @test dest.L3.G.A.S == ps.L3.G.A.S
    @test dest.L3.G.B == ps.L3.G.B

    # the layout can be rebuilt if it is not to hand
    @test flatten!(similar(v), ps) == v
end

# Measured from inside a function, which is the claim that matters: `flatten!` allocates nothing when
# called from compiled code, such as an optimizer inner loop.
@testset "the in-place forms do not allocate" begin
    ps = sample_parameters()
    v, layout = flatten(ps)
    buf = similar(v)
    dest = unflatten(layout, zero(v))
    @test min_allocated(collect, v) > 0
    @test min_allocated(flatten!, buf, ps, layout) == 0
    @test min_allocated(unflatten!, dest, layout, v) == 0
end

# `unflatten` walks each branch with `_unrolled_map` rather than `Base.map`, which unrolls a tuple
# only up to 32 elements and drops to an abstract `Any32` fallback beyond that. This pins concrete
# inference past 32 children for both the vector and Jacobian overloads.
@testset "unflatten stays inferable past 32 children" begin
    keys40 = ntuple(i -> Symbol(:p, i), 40)
    wide = NetworkParameters(NamedTuple{keys40}(ntuple(i -> [Float64(i)], 40)))
    v, layout = flatten(wide)
    @test isconcretetype(only(Base.return_types(unflatten, Tuple{
        typeof(layout), Vector{Float64}})))
    @test unflatten(layout, v) == wide
    # the Jacobian overload is a second set of methods over the same helper, and drops to the same
    # fallback if it is ever written back as a `map`
    @test isconcretetype(only(Base.return_types(unflatten, Tuple{
        typeof(layout), Matrix{Float64}})))
    @test unflatten(layout, reshape(v, 40, 1)).p7 == [7.0;;]
end

@testset "length mismatches are caught" begin
    ps = NetworkParameters((a = [1.0, 2.0],))
    _, layout = flatten(ps)
    @test_throws DimensionMismatch flatten!(zeros(3), ps, layout)
    @test_throws DimensionMismatch unflatten!(ps, layout, zeros(3))
end

# The in-place forms pair a branch with its layout by key, as the in-place walks pair two sets: a set
# whose keys are in another order, or have other names, raises rather than writing each leaf into
# another leaf's range or copying by position.
@testset "key mismatches with the layout are caught" begin
    for T in (Float32, Float64)
        layout = parameterlayout((a = T[1], b = T[2, 3]))
        crossed = (b = T[5], a = T[6, 7])
        v = zeros(T, 3)
        @test_throws "differ from the keys of the layout" flatten!(v, crossed, layout)
        @test_throws "differ from the keys of the layout" unflatten!(crossed, layout, T[1, 2, 3])
        @test v == zeros(T, 3)
        @test crossed == (b = T[5], a = T[6, 7])

        # keys of other names, in a set of the layout's shape
        renamed = (c = T[5], d = T[6, 7])
        @test_throws "differ from the keys of the layout" flatten!(v, renamed, layout)
        @test_throws "differ from the keys of the layout" unflatten!(renamed, layout, T[1, 2, 3])
        @test v == zeros(T, 3)
        @test renamed == (c = T[5], d = T[6, 7])

        # the message names the set and the layout, not their places in the walk
        @test_throws ArgumentError("the keys of the set, (:c, :d), differ from the keys of the layout, (:a, :b)") flatten!(
            v, renamed, layout)

        # a mismatch below the top level raises too, and writes nothing before it
        nested = parameterlayout((a = T[1, 2], b = (c = T[3],)))
        deep = (a = T[5, 6], b = (d = T[7],))
        w = zeros(T, 3)
        @test_throws "differ from the keys of the layout" flatten!(w, deep, nested)
        @test w == zeros(T, 3)
        @test_throws "differ from the keys of the layout" unflatten!(deep, nested, T[1, 2, 3])
        @test deep == (a = T[5, 6], b = (d = T[7],))

        # a `Tuple` branch of another width
        pair = parameterlayout((T[1], T[2, 3]))
        @test_throws "a branch of the set has width 1 where the layout has width 2" flatten!(
            v, (T[5],), pair)
        @test v == zeros(T, 3)

        # a `NamedTuple` branch against a `TupleLayout`, and a `Tuple` branch against a
        # `NestedLayout`, raise `ArgumentError` and write nothing
        tl = parameterlayout(NetworkParameters((a = (T[1, 2], T[3]),)))
        nt_bad = NetworkParameters((a = (x = T[9, 9], y = T[9]),))
        @test_throws r"^ArgumentError: a branch of the set has kind NamedTuple where the layout has kind TupleLayout" flatten!(
            v, nt_bad, tl)
        @test v == zeros(T, 3)
        @test_throws r"^ArgumentError: a branch of the set has kind NamedTuple where the layout has kind TupleLayout" unflatten!(
            nt_bad, tl, T[1, 2, 3])
        @test nt_bad == NetworkParameters((a = (x = T[9, 9], y = T[9]),))

        nl = parameterlayout(NetworkParameters((a = (x = T[1, 2], y = T[3]),)))
        tup_bad = NetworkParameters((a = (T[9, 9], T[9]),))
        @test_throws r"^ArgumentError: a branch of the set has kind Tuple where the layout has kind NestedLayout" flatten!(
            v, tup_bad, nl)
        @test v == zeros(T, 3)
        @test_throws r"^ArgumentError: a branch of the set has kind Tuple where the layout has kind NestedLayout" unflatten!(
            tup_bad, nl, T[1, 2, 3])
        @test tup_bad == NetworkParameters((a = (T[9, 9], T[9]),))

        # a branch against a `LeafLayout` raises `ArgumentError` before any earlier leaf is written
        ll = parameterlayout(NetworkParameters((a = T[1], b = T[2, 3])))
        nt_leaf_bad = NetworkParameters((a = T[9], b = (x = T[8], y = T[7])))
        @test_throws r"^ArgumentError: a branch of the set has kind NamedTuple where the layout has kind LeafLayout" flatten!(
            v, nt_leaf_bad, ll)
        @test v == zeros(T, 3)
        @test_throws r"^ArgumentError: a branch of the set has kind NamedTuple where the layout has kind LeafLayout" unflatten!(
            nt_leaf_bad, ll, T[1, 2, 3])
        @test nt_leaf_bad == NetworkParameters((a = T[9], b = (x = T[8], y = T[7])))

        tup_leaf_bad = NetworkParameters((a = T[9], b = (T[8], T[7])))
        @test_throws r"^ArgumentError: a branch of the set has kind Tuple where the layout has kind LeafLayout" flatten!(
            v, tup_leaf_bad, ll)
        @test v == zeros(T, 3)
        @test_throws r"^ArgumentError: a branch of the set has kind Tuple where the layout has kind LeafLayout" unflatten!(
            tup_leaf_bad, ll, T[1, 2, 3])
        @test tup_leaf_bad == NetworkParameters((a = T[9], b = (T[8], T[7])))
    end
end

# The main docstring of `unflatten` is bound to its method, so the manual shows it and its doctest runs.
@testset "the docstring of unflatten(layout, v) is bound" begin
    @test occursin("Rebuild the parameter set that", string(@doc unflatten))
end

@testset "an immutable leaf cannot be written in place" begin
    ps = NetworkParameters((a = 1.5,))
    _, layout = flatten(ps)
    @test_throws ArgumentError unflatten!(ps, layout, [2.5])
end

@testset "splitting a Jacobian by parameter block" begin
    ps = NetworkParameters((L1 = (W = [1.0 2.0], b = [3.0]),))
    _, layout = flatten(ps)
    J = reshape(collect(1.0:9.0), 3, 3)     # 3 flat parameters, 3 outputs
    blocks = unflatten(layout, J)
    @test blocks.L1.W == J[1:2, :]
    @test blocks.L1.b == J[3:3, :]
end

@testset "wrapping in a NetworkParameters costs nothing extra" begin
    # the element type is derived at construction, so this pins that it folds to a constant rather
    # than being computed at run time
    plain = (a = [1.0, 2.0], b = [3.0])
    wrapped = NetworkParameters(plain)
    @test isconcretetype(only(Base.return_types(NetworkParameters, Tuple{typeof(plain)})))

    w, lw = flatten(wrapped)
    _, lb = flatten(plain)
    @test isconcretetype(only(Base.return_types(unflatten, Tuple{
        typeof(lw), Vector{Float64}})))

    @test n_independent(min_allocated(unflatten, lw, w), min_allocated(unflatten, lb, w);
        tolerance = 64)
end

@testset "the empty set flattens to an empty vector" begin
    v, layout = flatten(NetworkParameters(NamedTuple()))
    @test v isa Vector{Union{}}
    @test isempty(v)
    @test length(layout) == 0
end
