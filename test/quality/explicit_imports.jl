using ExplicitImports
using NeuralNetworkParameters
using Test

# Each name in an ignore tuple carries its owner in a comment.
const NON_PUBLIC_QUALIFIED = (
    :ArrayStyle,      # Base.Broadcast
    :BroadcastStyle,  # Base
    :Broadcasted,     # Base.Broadcast
    :backing         # ChainRulesCore
)

# Extension ignore tuples are defined first because `test_explicit_imports` on the
# root package also walks any extension already loaded in the same worker process.
const HDF5_EXT_NON_PUBLIC_IMPORTS = (
    :PARAMETER_TYPE_REGISTRY,  # NeuralNetworkParameters
    :h5load,                   # NeuralNetworkParameters
    :h5save,                   # NeuralNetworkParameters
    :load,                     # NeuralNetworkParameters
    :parameter_type_name,      # NeuralNetworkParameters
    :save                     # NeuralNetworkParameters
)
const HDF5_EXT_NON_PUBLIC_QUALIFIED = (
    :Dataset,      # HDF5
    :File,         # HDF5
    :Group,        # HDF5
    :H5DataStore  # HDF5
)
const ZYGOTERULES_EXT_NON_PUBLIC_QUALIFIED = (
    :literal_getproperty,  # ZygoteRules
    :pullback             # ZygoteRules
)

test_explicit_imports(NeuralNetworkParameters;
    no_implicit_imports = false,  # ChainRulesCore
    all_explicit_imports_are_public = (; ignore = HDF5_EXT_NON_PUBLIC_IMPORTS),
    all_qualified_accesses_are_public = (;
        ignore = (NON_PUBLIC_QUALIFIED..., HDF5_EXT_NON_PUBLIC_QUALIFIED...,
        ZYGOTERULES_EXT_NON_PUBLIC_QUALIFIED...)))

using HDF5
const HDF5_EXT = Base.get_extension(NeuralNetworkParameters, :HDF5Ext)
@test HDF5_EXT isa Module
test_explicit_imports(HDF5_EXT;
    no_implicit_imports = false,  # HDF5, NeuralNetworkParameters
    all_explicit_imports_are_public = (; ignore = HDF5_EXT_NON_PUBLIC_IMPORTS),
    all_qualified_accesses_are_public = (; ignore = HDF5_EXT_NON_PUBLIC_QUALIFIED))

using ZygoteRules
const ZYGOTERULES_EXT = Base.get_extension(NeuralNetworkParameters, :ZygoteRulesExt)
@test ZYGOTERULES_EXT isa Module
test_explicit_imports(ZYGOTERULES_EXT;
    no_implicit_imports = false,  # NeuralNetworkParameters
    all_qualified_accesses_are_public = (; ignore = ZYGOTERULES_EXT_NON_PUBLIC_QUALIFIED))
