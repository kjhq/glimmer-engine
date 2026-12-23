# The model a build contains. This fork ships one: Muse Glimmer, its library under src/models/museglimmer (named
# model_museglimmer, in the namespace basalt::models::museglimmer, with make_adapter()). The list form is upstream Basalt's.

# Every model that ships: the architecture ids, as `general.architecture` names them.
set(BASALT_BUILTIN_MODELS museglimmer)

# BASALT_MODELS stays for scripts that pass it: "all" (the default) and "museglimmer" name the same build.
set(BASALT_MODELS all CACHE STRING
    "Models to build: all (the default), or a semicolon list from: ${BASALT_BUILTIN_MODELS}")
string(REPLACE ";" ", " _basalt_valid "${BASALT_BUILTIN_MODELS}")
if(NOT BASALT_MODELS)
  message(FATAL_ERROR "BASALT_MODELS is empty: leave it out, or give: ${_basalt_valid}")
endif()
# The resolved list, as a normal variable over the cache entry for the rest of the configure.
if(BASALT_MODELS STREQUAL "all")
  set(BASALT_MODELS ${BASALT_BUILTIN_MODELS})
endif()

list(REMOVE_DUPLICATES BASALT_MODELS)
foreach(_m IN LISTS BASALT_MODELS)
  if(NOT _m IN_LIST BASALT_BUILTIN_MODELS)
    message(FATAL_ERROR "BASALT_MODELS names '${_m}', which this fork does not build. Valid: all, ${_basalt_valid}. "
                        "Upstream Basalt (github.com/jesdga95/basalt) has the other models")
  endif()
endforeach()

foreach(_m IN LISTS BASALT_BUILTIN_MODELS)
  string(TOUPPER ${_m} _up)
  if(_m IN_LIST BASALT_MODELS)
    set(BASALT_MODEL_${_up} ON)
  else()
    set(BASALT_MODEL_${_up} OFF)
  endif()
endforeach()
message(STATUS "basalt: models ${BASALT_MODELS}")

# The registration list the composition root (src/models/builtin.cpp) expands, one entry per built model.
set(_basalt_registrations "")
foreach(_m IN LISTS BASALT_MODELS)
  string(APPEND _basalt_registrations "BASALT_BUILT_MODEL(${_m})\n")
endforeach()
file(CONFIGURE OUTPUT ${CMAKE_BINARY_DIR}/generated/builtin_models.inc CONTENT "${_basalt_registrations}" @ONLY)

# The flag table's rows hold a bit per model in this order (src/model/flag_table.cpp).
string(REPLACE ";" "," _basalt_known "${BASALT_BUILTIN_MODELS}")
string(REPLACE ";" "," _basalt_built "${BASALT_MODELS}")
