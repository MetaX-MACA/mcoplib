cmake_minimum_required(VERSION 3.26)
project(mcoplib LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
#list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/cmake)

# the default CMAKE_BUILD_TYPE is Release
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE "Release")
endif()

include(${CMAKE_CURRENT_LIST_DIR}/cmake/utils.cmake)
#python
find_package(Python COMPONENTS Interpreter Development.Module ${SKBUILD_SABI_COMPONENT} REQUIRED)
message(STATUS  "PYTHON CMAKE ENVS Python_EXECUTABLE:${Python_EXECUTABLE} Python_LIBRARIES:${Python_LIBRARIES} Python_SITELIB:${Python_SITELIB} Python_INCLUDE_DIRS:${Python_INCLUDE_DIRS} Python_SITEARCH:${Python_SITEARCH} Python_VERSION:${Python_VERSION}")


# 自动获取 Python 的 site-packages 目录
if(DEFINED Python_SITELIB)
    set(PYTHON_PACKAGE ${Python_SITELIB})
elseif(DEFINED Python_SITEARCH)
    set(PYTHON_PACKAGE ${Python_SITEARCH})
else()
    execute_process(
        COMMAND ${Python_EXECUTABLE} -c "from distutils.sysconfig import get_python_lib; print(get_python_lib())"
        OUTPUT_VARIABLE PYTHON_PACKAGE
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
endif()
message(STATUS "Python package path: ${PYTHON_PACKAGE}")

if(NOT DEFINED VENDOR_TYPE)
    set(VENDOR_TYPE "Metax")
endif()

set(pybind11_DIR "${PYTHON_PACKAGE}/pybind11/share/cmake/pybind11")
message("pybind11_DIR = ${pybind11_DIR}")
find_package(pybind11 CONFIG REQUIRED)
include_directories(
    ${PYTHON_INCLUDE_DIRS}
    ${pybind11_INCLUDE_DIRS}
)

#
# Update cmake's `CMAKE_PREFIX_PATH` with torch location.
#
append_cmake_prefix_path("torch" "torch.utils.cmake_prefix_path")
find_package(Torch REQUIRED)


message(STATUS "torch compile env TORCH_INSTALL_PREFIX:${TORCH_INSTALL_PREFIX}")

option(USE_MACA "Enable MACA Support" ON)
option(ENABLE_BLAS_API "Enable blas api for fused moe" ON)

if (USE_MACA)
  message(STATUS "###########################")
  message(STATUS "Detected Using MACA")
  message(STATUS "###########################")

  add_compile_definitions(
    MACA_VERSION_MAJOR=${MACA_VERSION_MAJOR}
    MACA_VERSION_MINOR=${MACA_VERSION_MINOR}
    MACA_VERSION_PATCH=${MACA_VERSION_PATCH}
    MACA_VERSION_BUILD=${MACA_VERSION_BUILD}

    # add vLLM ops macro
    VLLM_ENABLE_KIMI_K3_ATTN_RES
    VLLM_ENABLE_FUSED_KDA_DECODE
    VLLM_ENABLE_FUSED_GDN_DECODE
    VLLM_ENABLE_BEAM_KERNELS
    ENABLE_FP8
    # The LUT-B MoE GEMM and fused MQA top-k ops provide MACA (SM80) fallback
    # implementations. Under USE_MACA the LUT-B tcgen05/deep_gemm path is
    # compiled out, and fused MQA top-k is fallback-only (its SM90/SM100
    # kernels were removed); these macros enable both ops and their bindings.
    VLLM_ENABLE_LUT_B_MOE
    VLLM_ENABLE_FUSED_MQA_TOPK
  )
  message(STATUS "MACA version: ${MACA_VERSION_MAJOR}.${MACA_VERSION_MINOR}.${MACA_VERSION_PATCH}.${MACA_VERSION_BUILD}")

  set(MACA_PATH "$ENV{MACA_PATH}")
  add_compile_definitions(USE_MACA)

  if (MACA_PATH AND EXISTS ${MACA_PATH})
    message(STATUS "MACA found at ${MACA_PATH}")
  else()
    message(FATAL_ERROR "MACA not found or invalid path, please check your MACA_PATH")
  endif()
endif()


install(CODE "set(CMAKE_INSTALL_LOCAL_ONLY TRUE)" ALL_COMPONENTS)

#
# Supported python versions.  These versions will be searched in order, the
# first match will be selected.  These should be kept in sync with setup.py.
#
set(PYTHON_SUPPORTED_VERSIONS "3.9" "3.10" "3.11" "3.12")

set(TORCH_SUPPORTED_VERSION_CUDA "2.10.0")

find_python_from_executable(${VLLM_PYTHON_EXECUTABLE} "${PYTHON_SUPPORTED_VERSIONS}")

# Supported NVIDIA architectures.
# This check must happen after find_package(Torch) because that's when CMAKE_CUDA_COMPILER_VERSION gets defined
if(DEFINED CMAKE_CUDA_COMPILER_VERSION AND
   CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.8)
  set(CUDA_SUPPORTED_ARCHS "8.0;8.6;8.7;8.9;9.0;10.0;10.1;12.0")
else()
  set(CUDA_SUPPORTED_ARCHS "8.0;8.6;8.7;8.9;9.0")
endif()

set(MCOPLIB_GPU_LANG "CUDA")


# For cuda we want to be able to control which architectures we compile for on
# a per-file basis in order to cut down on compile time. So here we extract
# the set of architectures we want to compile for and remove the from the
# CMAKE_CUDA_FLAGS so that they are not applied globally.
#
clear_cuda_arches(CUDA_ARCH_FLAGS)
clear_torch_arches(CUDA_ARCH_FLAGS)
extract_unique_cuda_archs_ascending(CUDA_ARCHS "${CUDA_ARCH_FLAGS}")
message(STATUS "CUDA target architectures CUDA_ARCHS: ${CUDA_ARCHS} CUDA_ARCH_FLAGS:${CUDA_ARCH_FLAGS} CMAKE_CUDA_FLAGS:${CMAKE_CUDA_FLAGS}")
# Filter the target architectures by the supported supported archs
# since for some files we will build for all CUDA_ARCHS.
cuda_archs_loose_intersection(CUDA_ARCHS
  "${CUDA_SUPPORTED_ARCHS}" "${CUDA_ARCHS}")
message(STATUS "CUDA supported target architectures: CUDA_ARCHS: ${CUDA_ARCHS} CUDA_SUPPORTED_ARCHS:${CUDA_SUPPORTED_ARCHS}")

get_torch_gpu_compiler_flags(MCOPLIB_GPU_FLAGS ${MCOPLIB_GPU_LANG} USE_MACA)

#
# Set nvcc parallelism.
#
if(NVCC_THREADS AND MCOPLIB_GPU_LANG STREQUAL "CUDA")
  list(APPEND MCOPLIB_GPU_FLAGS "--threads=${NVCC_THREADS}")
endif()

####build sub project ENV

option(BUILD_VLLM_SUBMODULE "Build the vllm op kernels subproject" ON)
option(BUILD_SGLANG_SUBMODULE "Build the sglang op kernels subproject" ON)
option(BUILD_LMDEPLOY_SUBMODULE "Build the lmdeploy op kernels subproject" ON)
option(BUILD_DEFAULT_OP_SUBMODULE "Build the default op kernels subproject" ON)


# 如果存在环境变量，则覆盖默认设置
if(DEFINED ENV{BUILD_VLLM_SUBMODULE})
    set(BUILD_VLLM_SUBMODULE "$ENV{BUILD_VLLM_SUBMODULE}")
endif()

if(DEFINED ENV{BUILD_SGLANG_SUBMODULE})
    set(BUILD_SGLANG_SUBMODULE "$ENV{BUILD_SGLANG_SUBMODULE}")
endif()

if(DEFINED ENV{BUILD_LMDEPLOY_SUBMODULE})
    set(BUILD_LMDEPLOY_SUBMODULE "$ENV{BUILD_LMDEPLOY_SUBMODULE}")
endif()

if(DEFINED ENV{BUILD_DEFAULT_OP_SUBMODULE})
    set(BUILD_DEFAULT_OP_SUBMODULE "$ENV{BUILD_DEFAULT_OP_SUBMODULE}")
endif()


#########trap kernel debug#############
if(DEFINED ENV{CUDA_PATH})
    set(CUDA_PATH "$ENV{CUDA_PATH}")
else()
    message(FATAL_ERROR "CUDA_PATH env var not set before compile project, please set.")
endif()
set(CUCC_PATH "$ENV{CUCC_PATH}")
include_directories(${CUCC_PATH}/include)
include_directories(${CUDA_PATH}/include)

#add trap kernel debug source code line info
if(DEFINED ENV{DEBUG_LINE_INFO})
  message(STATUS "Add compile params for debug source code line info when happen trap kernel")
  add_compile_options(
    $<$<COMPILE_LANGUAGE:CUDA>:--generate-line-info> 
  )
endif()
##################gptq marlin build switch#######################
option(GLOBAL_ENABLE_BUILD_GPTQ_MARLIN "Default not build the gptq marlin op kernels " OFF)
# 如果存在环境变量，则覆盖默认设置
if(DEFINED ENV{ENABLE_BUILD_GPTQ_MARLIN_OP})
    message(STATUS "mcoplib build option ENV ENABLE_BUILD_GPTQ_MARLIN_OP:$ENV{ENABLE_BUILD_GPTQ_MARLIN_OP}")
    string(TOLOWER "$ENV{ENABLE_BUILD_GPTQ_MARLIN_OP}" _val)
    if (_val STREQUAL "1" OR _val STREQUAL "on" OR _val STREQUAL "true")
        set(GLOBAL_ENABLE_BUILD_GPTQ_MARLIN ON)
    else()
        set(GLOBAL_ENABLE_BUILD_GPTQ_MARLIN OFF)
    endif()
endif()

if (GLOBAL_ENABLE_BUILD_GPTQ_MARLIN)
  add_definitions(-DENABLE_BUILD_GPTQ_MARLIN_OP)
endif()
#
# Use FetchContent for C++ dependencies that are compiled as part of vLLM's build process.
# setup.py will override FETCHCONTENT_BASE_DIR to play nicely with sccache.
# Each dependency that produces build artifacts should override its BINARY_DIR to avoid
# conflicts between build types. It should instead be set to ${CMAKE_BINARY_DIR}/<dependency>.
#
set(VLLM_SRC_DIR ${CMAKE_SOURCE_DIR}/op/vllm)

if (BUILD_VLLM_SUBMODULE) 
  message(STATUS "Starting to build vllm op kernels submodule...")

  #
  # _C extension
  #

  set(VLLM_EXT_SRC
    "${VLLM_SRC_DIR}/mamba/mamba_ssm/selective_scan_fwd.cu"
    "${VLLM_SRC_DIR}/cache_kernels.cu"
    "${VLLM_SRC_DIR}/cache_kernels_fused.cu"
    "${VLLM_SRC_DIR}/attention/paged_attention_v1.cu"
    "${VLLM_SRC_DIR}/attention/paged_attention_v2.cu"
    "${VLLM_SRC_DIR}/attention/merge_attn_states.cu"
    "${VLLM_SRC_DIR}/pos_encoding_kernels.cu"
    "${VLLM_SRC_DIR}/activation_kernels.cu"
    "${VLLM_SRC_DIR}/layernorm_kernels.cu"
    "${VLLM_SRC_DIR}/layernorm_quant_kernels.cu"
    "${VLLM_SRC_DIR}/fused_qknorm_rope_kernel.cu"
    "${VLLM_SRC_DIR}/step5_qknorm_rope_fp8_cache_kernel.cu"
    "${VLLM_SRC_DIR}/minimax_reduce_rms_kernel.cu"
    "${VLLM_SRC_DIR}/fused_deepseek_v4_qnorm_rope_kv_insert_kernel.cu"
    "${VLLM_SRC_DIR}/fused_deepseek_v4_qnorm_rope_kv_insert_kernel_bf16.cu"
    "${VLLM_SRC_DIR}/fused_minimax_m3_qknorm_rope_kv_insert_kernel.cu"
    "${VLLM_SRC_DIR}/fused_kimi_k3_mla_key_concat_kv_cache_kernel.cu"
    "${VLLM_SRC_DIR}/sampler.cu"
    "${VLLM_SRC_DIR}/topk.cu"
    "${VLLM_SRC_DIR}/candidate_blocks.cu"
    "${VLLM_SRC_DIR}/region_topk_ids.cu"
    "${VLLM_SRC_DIR}/prepare_topk_scores.cu"
    "${VLLM_SRC_DIR}/dsv3_fused_a_gemm.cu"
    # cuda_view.cu requires the stable from_blob deleter API (Torch 2.11+).
    # Excluded from this Torch 2.10 stable-ABI target.
    "${VLLM_SRC_DIR}/quantization/gptq/q_gemm.cu"
    "${VLLM_SRC_DIR}/quantization/gptq/hgemm_gptq_format_awq_legacy.cu"
    "${VLLM_SRC_DIR}/quantization/gptq/hgemm_gptq_format_exllama_v2.cu"
    "${VLLM_SRC_DIR}/quantization/gptq/hgemm_gptq_format_exllama_v1.cu"
    "${VLLM_SRC_DIR}/quantization/gptq/hgemm_gptq_format_plain_v2.cu"
    "${VLLM_SRC_DIR}/quantization/gptq/hgemm_gptq_format_plain_v1.cu"
    "${VLLM_SRC_DIR}/attention/dcp_stable_topk.cu"
    "${VLLM_SRC_DIR}/quantization/compressed_tensors/int8_quant_kernels.cu"
    "${VLLM_SRC_DIR}/quantization/w8a8/fp8/common.cu"
    "${VLLM_SRC_DIR}/quantization/w8a8/fp8/per_token_group_quant.cu"
    "${VLLM_SRC_DIR}/quantization/w8a8/int8/per_token_group_quant.cu"
    "${VLLM_SRC_DIR}/quantization/fused_kernels/fused_layernorm_dynamic_per_token_quant.cu"
    "${VLLM_SRC_DIR}/quantization/fused_kernels/fused_silu_mul_block_quant.cu"
    "${VLLM_SRC_DIR}/quantization/fused_kernels/masked_m_swiglustep_mul_per_block_quant.cu"
    "${VLLM_SRC_DIR}/custom_all_gather_reduce_scatter.cu"
    "${VLLM_SRC_DIR}/custom_all_gather_reduce_scatter_ops.cpp"
    "${VLLM_SRC_DIR}/custom_all_reduce.cu"
    "${VLLM_SRC_DIR}/quantization/gguf/gguf_kernel.cu"
    "${VLLM_SRC_DIR}/quantization/activation_kernels.cu"
    "${VLLM_SRC_DIR}/quantization/awq/gemm_kernels.cu"
    "${VLLM_SRC_DIR}/permute_cols.cu"
    "${VLLM_SRC_DIR}/kimi_k3/fused_kda_decode_kernel.cu"
    "${VLLM_SRC_DIR}/kimi_k3/attn_res_kernel.cu"
    "${VLLM_SRC_DIR}/cuda_utils_kernels.cu" 
    "${VLLM_SRC_DIR}/fused_unpack.cu"
    "${VLLM_SRC_DIR}/fp32_router_gemm_entry.cu"
    "${VLLM_SRC_DIR}/fp32_router_gemm.cu"
    "${VLLM_SRC_DIR}/ngram_embedding_kernels.cu"
    "${VLLM_SRC_DIR}/gdn/fused_gdn_decode_kernel.cu"
    "${VLLM_SRC_DIR}/attention/dcp_utils/dcp_direct_a2a_lse_reduce.cu"
    "${VLLM_SRC_DIR}/attention/dcp_utils/dcp_direct_kv_gather.cu"
    "${VLLM_SRC_DIR}/attention/dcp_utils/dcp_direct_q_gather.cu"
    "${VLLM_SRC_DIR}/vocab_parallel_embedding_kernels.cu"
    "${VLLM_SRC_DIR}/hisparse_kernels.cu"
    "${VLLM_SRC_DIR}/nvfp4_ds_mla_cache_kernels.cu"
    "${VLLM_SRC_DIR}/beam/allreduce_norm.cu"
    "${VLLM_SRC_DIR}/quantization/hadamard_transform_cuda.cu"
    "${VLLM_SRC_DIR}/cuda_view.cu"
    "${VLLM_SRC_DIR}/fused_mqa_topk/fused_mqa_topk.cu"
    "${VLLM_SRC_DIR}/torch_bindings.cpp")

  # Match the optimization level used by the validated reference kernel.
  set_source_files_properties(
    "${VLLM_SRC_DIR}/prepare_topk_scores.cu"
    "${VLLM_SRC_DIR}/step5_qknorm_rope_fp8_cache_kernel.cu"
    PROPERTIES COMPILE_OPTIONS "-O3")
    


    set_gencode_flags_for_srcs(
      SRCS "${VLLM_EXT_SRC}"
      CUDA_ARCHS "${CUDA_ARCHS}")


  message(STATUS "Enabling C extension.")
  define_gpu_extension_target(
    _C
    DESTINATION mcoplib
    LANGUAGE ${MCOPLIB_GPU_LANG}
    SOURCES ${VLLM_EXT_SRC}
    COMPILE_FLAGS ${MCOPLIB_GPU_FLAGS}
    ARCHITECTURES ${VLLM_GPU_ARCHES}
    INCLUDE_DIRECTORIES ${VLLM_SRC_DIR}
    USE_SABI 3.10
    WITH_SOABI)

  target_compile_definitions(_C PRIVATE
    TORCH_TARGET_VERSION=0x020A000000000000ULL
    MCOPLIB_STABLE_ABI=1)
  if(MCOPLIB_GPU_LANG STREQUAL "CUDA")
    target_compile_definitions(_C PRIVATE USE_CUDA)
  endif()

  #添加编译参数
  target_compile_options(_C PRIVATE 
  $<$<COMPILE_LANGUAGE:CUDA>:
  --Wno-maca-min-blocks-per-multiprocessor
  --Wno-ignored-attributes
  --Wno-macro-redefined
  --Wno-pass-failed
  --Wno-maca-compat
  --offload-arch=xcore1000  --offload-arch=xcore1008 --offload-arch=xcore1500 --offload-arch=xcore1600
  >)

  #
  # _moe_C extension
  #

  set(VLLM_MOE_EXT_SRC
    "${VLLM_SRC_DIR}/moe/torch_bindings.cpp"
    "${VLLM_SRC_DIR}/moe/moe_align_sum_kernels.cu"
    #"${VLLM_SRC_DIR}/moe/moe_lora_align_sum_kernels.cu"
    "${VLLM_SRC_DIR}/moe/topk_softmax_kernels.cu"
    "${VLLM_SRC_DIR}/moe/topk_softplus_sqrt_kernels.cu"
    "${VLLM_SRC_DIR}/moe/grouped_topk_kernels.cu"
    "${VLLM_SRC_DIR}/moe/dsv3_router_gemm_bf16_out.cu"
    "${VLLM_SRC_DIR}/moe/dsv3_router_gemm_entry.cu"
    "${VLLM_SRC_DIR}/moe/dsv3_router_gemm_float_out.cu"
    "${VLLM_SRC_DIR}/moe/permute_unpermute_kernels/moe_permute_unpermute_kernel.cu"
    "${VLLM_SRC_DIR}/moe/fused_globalize_align_block_size.cu"
    "${VLLM_SRC_DIR}/moe/muse_spark_routing.cu"
    "${VLLM_SRC_DIR}/moe/lut_b_moe_gemm.cu"
    )


  if (USE_MACA AND ENABLE_BLAS_API)
    #list(APPEND VLLM_MOE_EXT_SRC "${VLLM_SRC_DIR}/moe/moe_ops.cpp")

    set(MCBLAS_INCLUDE_DIR $ENV{MACA_PATH}/include/mcblas)
    set(MCBLAS_LIB $ENV{MACA_PATH}/lib/libmcblas.so)
  endif()

  #if(MCOPLIB_GPU_LANG STREQUAL "CUDA")
  #  list(APPEND VLLM_MOE_EXT_SRC "${VLLM_SRC_DIR}/moe/moe_wna16.cu")
  #endif()

  set_gencode_flags_for_srcs(
    SRCS "${VLLM_MOE_EXT_SRC}"
    CUDA_ARCHS "${CUDA_ARCHS}")

  #if(MCOPLIB_GPU_LANG STREQUAL "CUDA")
  #  set(VLLM_MOE_WNA16_SRC
  #    "${VLLM_SRC_DIR}/moe/moe_wna16.cu")

  #  set_gencode_flags_for_srcs(
  #    SRCS "${VLLM_MOE_WNA16_SRC}"
  #    CUDA_ARCHS "${CUDA_ARCHS}")

  #  list(APPEND VLLM_MOE_EXT_SRC "${VLLM_MOE_WNA16_SRC}")
  #  # 9.0 for latest bf16 atomicAdd PTX
  #  cuda_archs_loose_intersection(MARLIN_MOE_ARCHS "8.0;8.7;9.0+PTX" "${CUDA_ARCHS}")
  #endif()

  if(MCOPLIB_GPU_LANG STREQUAL "CUDA")
    set(MOE_PERMUTE_SRC
        "${VLLM_SRC_DIR}/moe/moe_permute_unpermute_op.cu")

    set_gencode_flags_for_srcs(
      SRCS "${MARLIN_PERMUTE_SRC}"
      CUDA_ARCHS "${MOE_PERMUTE_ARCHS}")

    list(APPEND VLLM_MOE_EXT_SRC "${MOE_PERMUTE_SRC}")
  endif()
  message(STATUS "Enabling moe extension.")

  set(BLAS_API_ARGS "")
  if(USE_MACA AND ENABLE_BLAS_API)
    message(STATUS "Blas API for fused moe enabled")
    list(APPEND BLAS_API_ARGS 
        INCLUDE_DIRECTORIES ${MCBLAS_INCLUDE_DIR}
        LIBRARIES ${MCBLAS_LIB})
  endif()

  define_gpu_extension_target(
    _moe_C
    DESTINATION mcoplib
    LANGUAGE ${MCOPLIB_GPU_LANG}
    SOURCES ${VLLM_MOE_EXT_SRC}
    COMPILE_FLAGS ${MCOPLIB_GPU_FLAGS}
    ARCHITECTURES ${VLLM_GPU_ARCHES}
    INCLUDE_DIRECTORIES ${VLLM_SRC_DIR}
    ${BLAS_API_ARGS}
    USE_SABI 3.10
    WITH_SOABI)
  target_compile_definitions(_moe_C PRIVATE
    TORCH_TARGET_VERSION=0x020A000000000000ULL
    MCOPLIB_STABLE_ABI=1)
  if(MCOPLIB_GPU_LANG STREQUAL "CUDA")
    target_compile_definitions(_moe_C PRIVATE USE_CUDA)
  endif()
  target_compile_options(_moe_C PRIVATE 
  $<$<COMPILE_LANGUAGE:CUDA>:
  --Wno-maca-min-blocks-per-multiprocessor
  --Wno-ignored-attributes
  --Wno-macro-redefined
  --Wno-pass-failed
  --Wno-maca-compat
  --offload-arch=xcore1000  --offload-arch=xcore1008 --offload-arch=xcore1500 --offload-arch=xcore1600>)
endif()


if(NOT DEFINED EXT_SUFFIX)
  set(EXT_SUFFIX ".so")
endif()

if (BUILD_LMDEPLOY_SUBMODULE)
  message(STATUS "Starting to build lmdeploy op kernels submodule...")
  #############lmdeploy ops start ###############
  set(LMDEPLOY_SRCS_DIR ${CMAKE_CURRENT_SOURCE_DIR}/op/lmdeploy/ops)
  set(LMDEPLOY_EXT_SRC
      "${LMDEPLOY_SRCS_DIR}/pybind.cpp"
      "${LMDEPLOY_SRCS_DIR}/cache_kernels.cu"
      "${LMDEPLOY_SRCS_DIR}/attention/attention_kernels.cu"
      "${LMDEPLOY_SRCS_DIR}/pos_encoding_kernels.cu"
      )
  set_gencode_flags_for_srcs(
    SRCS "${LMDEPLOY_EXT_SRC}"
    CUDA_ARCHS "${CUDA_ARCHS}")
  #
  message(STATUS "Enabling lmdeploy_ops extension.")
  define_gpu_extension_target(
    lmdeploy
    DESTINATION mcoplib
    LANGUAGE ${MCOPLIB_GPU_LANG}
    SOURCES ${LMDEPLOY_EXT_SRC}
    COMPILE_FLAGS ${MCOPLIB_GPU_FLAGS}
    ARCHITECTURES ${VLLM_GPU_ARCHES}
    INCLUDE_DIRECTORIES ${LMDEPLOY_SRCS_DIR}
    INCLUDE_DIRECTORIES ${VLLM_SRC_DIR}/attention
    INCLUDE_DIRECTORIES ${VLLM_SRC_DIR})

  target_compile_options(lmdeploy PRIVATE 
    $<$<COMPILE_LANGUAGE:CUDA>:
    --Wno-maca-min-blocks-per-multiprocessor
    --Wno-ignored-attributes
    --Wno-macro-redefined
    --Wno-pass-failed
    --Wno-maca-compat
    --offload-arch=xcore1000  --offload-arch=xcore1008 --offload-arch=xcore1500 --offload-arch=xcore1600>)
  set_target_properties(lmdeploy PROPERTIES PREFIX "" SUFFIX "${EXT_SUFFIX}")

  #############lmdeploy ops end ###############
endif()


if (BUILD_DEFAULT_OP_SUBMODULE)
  message(STATUS "Starting to build default op kernels submodule...")
  ############mcoplib##############
  set(MCOPLIB_SRCS_DIR ${CMAKE_CURRENT_SOURCE_DIR}/op)
  set(MCOPLIB_EXT_SRC
      "${MCOPLIB_SRCS_DIR}/pybind.cpp"
      "${MCOPLIB_SRCS_DIR}/assign_extend_cache_locs.cu"
      "${MCOPLIB_SRCS_DIR}/fused_bias_dropout.cu"
      "${MCOPLIB_SRCS_DIR}/fused_rope.cu"
      "${MCOPLIB_SRCS_DIR}/fused_bias_swiglu.cu"
      "${MCOPLIB_SRCS_DIR}/fused_repeat_kv.cu"
      "${MCOPLIB_SRCS_DIR}/fused_bias_gelu.cu"
      "${MCOPLIB_SRCS_DIR}/fused_rms_norm_dq.cu"
      "${MCOPLIB_SRCS_DIR}/qk_rms_norm.cu"
      "${MCOPLIB_SRCS_DIR}/indexer_norm_rope.cu"
      "${MCOPLIB_SRCS_DIR}/fused_softplus_sqrt.cu"
      "${MCOPLIB_SRCS_DIR}/moe_swiglu_dq.cu"
      "${MCOPLIB_SRCS_DIR}/moe_softmax_topk.cu"
      "${MCOPLIB_SRCS_DIR}/moe_init_routing_v4.cu"
      "${MCOPLIB_SRCS_DIR}/moe_init_routing_v4_mx4.cu"
      "${MCOPLIB_SRCS_DIR}/chunk_gated_delta_rule_fwd_h_native.cu"
      "${MCOPLIB_SRCS_DIR}/fused_sigmoid_gating_delta_rule_update_native.cu"
      "${MCOPLIB_SRCS_DIR}/all_reduce.cu"
      "${MCOPLIB_SRCS_DIR}/rotary_embedding.cu"
      "${MCOPLIB_SRCS_DIR}/moe_gather.cu"
      "${MCOPLIB_SRCS_DIR}/store_kv.cu"
      "${MCOPLIB_SRCS_DIR}/moe_scatter_dynamic_quant.cu"
      "${MCOPLIB_SRCS_DIR}/scale_dynamic_quant.cu"
      "${MCOPLIB_SRCS_DIR}/rope_train.cu"
      "${MCOPLIB_SRCS_DIR}/recv_from_attention_node_post_process.cu"
      "${MCOPLIB_SRCS_DIR}/send_to_attention_node_pre_process.cu"
      "${MCOPLIB_SRCS_DIR}/int8_quant_kernels.cu"
      "${MCOPLIB_SRCS_DIR}/silu_mul_quant_fp8_nopack.cu"
      "${MCOPLIB_SRCS_DIR}/fused_add_layernorm_per_token_quant_padding_output.cu"
      "${MCOPLIB_SRCS_DIR}/fused_add_gemma_rmsnorm_per_token_quant_padding_output.cu"
      "${MCOPLIB_SRCS_DIR}/rms_norm_dynamic_per_token_quant.cu"
      "${MCOPLIB_SRCS_DIR}/fused_moe_gate_deepseek.cu"
      "${MCOPLIB_SRCS_DIR}/moe_fused_gate_opt.cu"
      "${MCOPLIB_SRCS_DIR}/glm_attention_prepare.cu"
      "${MCOPLIB_SRCS_DIR}/fused_deepseekv4_qkv_rms_norm_rope.cu"
      "${MCOPLIB_SRCS_DIR}/fused_split_qkv_gemma_rmsnorm_rope.cu"
      "${MCOPLIB_SRCS_DIR}/fused_rmsnorm_rope_quant_reshape_and_cache.cu"
      "${MCOPLIB_SRCS_DIR}/fused_split_qkv_gemma_rmsnorm_rope_no_pack.cu"
      "${MCOPLIB_SRCS_DIR}/moe_step4_weighted_topk_gather.cu"
      "${MCOPLIB_SRCS_DIR}/fused_masked_situ_quant_int8_pack.cu"
      "${MCOPLIB_SRCS_DIR}/per_token_quant_int8.cu"
      "${MCOPLIB_SRCS_DIR}/router_bias_topk.cu"
      "${MCOPLIB_SRCS_DIR}/silu_mul_clamp_dsv4.cu"
      "${MCOPLIB_SRCS_DIR}/fused_silu_mul_clamp_quant_int8.cu"
      "${MCOPLIB_SRCS_DIR}/moe_finalize_routing.cu")
      
  list(APPEND MCOPLIB_EXT_SRC
      "${MCOPLIB_SRCS_DIR}/mhc_pre_big_fuse.cu"
      "${MCOPLIB_SRCS_DIR}/mhc_post_cuda.cu")

  if (GLOBAL_ENABLE_BUILD_GPTQ_MARLIN)
      list(APPEND MCOPLIB_EXT_SRC
        "${MCOPLIB_SRCS_DIR}/gptq_marlin.cu")
  endif()

  set_gencode_flags_for_srcs(
    SRCS "${MCOPLIB_EXT_SRC}"
    CUDA_ARCHS "${CUDA_ARCHS}")
  message(STATUS "Enabling lmdeploy_ops extension.")
  define_gpu_extension_target(
    op
    DESTINATION mcoplib
    LANGUAGE ${MCOPLIB_GPU_LANG}
    SOURCES ${MCOPLIB_EXT_SRC}
    COMPILE_FLAGS ${MCOPLIB_GPU_FLAGS}
    ARCHITECTURES ${VLLM_GPU_ARCHES}
    INCLUDE_DIRECTORIES ${MCOPLIB_SRCS_DIR}
    INCLUDE_DIRECTORIES ${CMAKE_CURRENT_SOURCE_DIR}/kernel
    INCLUDE_DIRECTORIES ${CMAKE_CURRENT_SOURCE_DIR}/include)
  set_target_properties(op PROPERTIES PREFIX "" SUFFIX "${EXT_SUFFIX}")

  target_compile_options(op PRIVATE 
    $<$<COMPILE_LANGUAGE:CUDA>:
    --Wno-maca-min-blocks-per-multiprocessor
    --Wno-ignored-attributes
    --Wno-macro-redefined
    --Wno-pass-failed
    --Wno-maca-compat
    --offload-arch=xcore1000  --offload-arch=xcore1008 --offload-arch=xcore1500 --offload-arch=xcore1600>)
endif()


if (BUILD_SGLANG_SUBMODULE)
  message(STATUS "Starting to build sglang op kernels submodule...")
  ############sglang-kernel##############
  set(SGLANG_KERNELS_SRCS_DIR ${CMAKE_CURRENT_SOURCE_DIR}/op/sglang)
  set(MCOPLIB_SGLANG_KERNEL_SRC
      "${SGLANG_KERNELS_SRCS_DIR}/csrc/allreduce/custom_all_reduce.cu"
      #"${SGLANG_KERNELS_SRCS_DIR}/csrc/attention/cascade.cu"
      "${SGLANG_KERNELS_SRCS_DIR}/csrc/attention/merge_attn_states.cu"
      "${SGLANG_KERNELS_SRCS_DIR}/csrc/attention/chunk_kda_fwd_intra_token_parallel.cu"
      "${SGLANG_KERNELS_SRCS_DIR}/csrc/attention/vertical_slash_index.cu"
      "${SGLANG_KERNELS_SRCS_DIR}/csrc/attention/fused_mla.cu"
      "${SGLANG_KERNELS_SRCS_DIR}/csrc/attention/sparse_mla_q8kv8_prefill.cu"
      "${SGLANG_KERNELS_SRCS_DIR}/csrc/attention/sparse_attention.cu"
      "${SGLANG_KERNELS_SRCS_DIR}/csrc/elementwise/activation.cu"
      "${SGLANG_KERNELS_SRCS_DIR}/csrc/elementwise/fused_add_rms_norm_kernel.cu"
      "${SGLANG_KERNELS_SRCS_DIR}/csrc/elementwise/fused_hc_head.cu"
      "${SGLANG_KERNELS_SRCS_DIR}/csrc/elementwise/rope.cu"
      "${SGLANG_KERNELS_SRCS_DIR}/csrc/elementwise/pos_enc.cu"
      "${SGLANG_KERNELS_SRCS_DIR}/csrc/elementwise/topk.cu"
      "${SGLANG_KERNELS_SRCS_DIR}/csrc/elementwise/topk_decode.cu"
      "${SGLANG_KERNELS_SRCS_DIR}/jit_kernels/fused_gemma_qknorm_rope.cu"
      "${SGLANG_KERNELS_SRCS_DIR}/jit_kernels/topk_v1.cu"
      "${SGLANG_KERNELS_SRCS_DIR}/jit_kernels/kpool_topk_transform.cu"
      "${SGLANG_KERNELS_SRCS_DIR}/jit_kernels/hisparse_spec.cu"
      "${SGLANG_KERNELS_SRCS_DIR}/jit_kernels/copy_cache_planned.cu"
      "${SGLANG_KERNELS_SRCS_DIR}/csrc/elementwise/copy.cu"
      "${SGLANG_KERNELS_SRCS_DIR}/csrc/elementwise/dsv4_norm_rope.cu"
      "${SGLANG_KERNELS_SRCS_DIR}/csrc/elementwise/concat_mla.cu"
      "${SGLANG_KERNELS_SRCS_DIR}/csrc/gemm/awq_kernel.cu"
      "${SGLANG_KERNELS_SRCS_DIR}/csrc/gemm/fused_wo_a_int8.cu"
      "${SGLANG_KERNELS_SRCS_DIR}/csrc/moe/moe_align_kernel.cu"
      "${SGLANG_KERNELS_SRCS_DIR}/csrc/moe/moe_fused_gate.cu"
      "${SGLANG_KERNELS_SRCS_DIR}/csrc/moe/moe_topk_softmax_kernels.cu"
      "${SGLANG_KERNELS_SRCS_DIR}/csrc/moe/prepare_moe_input.cu"
      "${SGLANG_KERNELS_SRCS_DIR}/csrc/moe/moe_sum.cu"
      "${SGLANG_KERNELS_SRCS_DIR}/csrc/moe/moe_sum_reduce.cu"
      "${SGLANG_KERNELS_SRCS_DIR}/csrc/speculative/eagle_utils.cu"
      "${SGLANG_KERNELS_SRCS_DIR}/csrc/speculative/speculative_sampling.cu"
      "${SGLANG_KERNELS_SRCS_DIR}/csrc/speculative/packbit.cu"
      "${SGLANG_KERNELS_SRCS_DIR}/csrc/speculative/ngram_utils.cu"
      "${SGLANG_KERNELS_SRCS_DIR}/csrc/grammar/apply_token_bitmask_inplace_cuda.cu"
      "${SGLANG_KERNELS_SRCS_DIR}/csrc/kvcacheio/transfer.cu"
      "${SGLANG_KERNELS_SRCS_DIR}/csrc/memory/store.cu"
      "${SGLANG_KERNELS_SRCS_DIR}/csrc/common_extension.cc"
      "${SGLANG_KERNELS_SRCS_DIR}/csrc/moe/moe_fused_gate_opt.cu"
      "${SGLANG_KERNELS_SRCS_DIR}/csrc/memory/weak_ref_tensor.cpp"
      "${SGLANG_KERNELS_SRCS_DIR}/csrc/quantization/int8_quant_kernels.cu"
      "${SGLANG_KERNELS_SRCS_DIR}/csrc/quantization/quantize_kernel.cu"
      "${SGLANG_KERNELS_SRCS_DIR}/csrc/quantization/fused_silu_mul_per_group_quant.cu"
      "${SGLANG_KERNELS_SRCS_DIR}/csrc/quantization/silu_mul_quant_varlen.cu"
      "${SGLANG_KERNELS_SRCS_DIR}/csrc/sgl_diffusion/elementwise/timestep_embedding.cu"
      "${SGLANG_KERNELS_SRCS_DIR}/csrc/quantization/fp8_quantize_kernel.cu"
      "${SGLANG_KERNELS_SRCS_DIR}/csrc/elementwise/fused_layernorm_dynamic_per_token_quant_custom.cu"
      "${SGLANG_KERNELS_SRCS_DIR}/csrc/elementwise/fused_layernorm_dynamic_per_group_quant.cu"
      "${SGLANG_KERNELS_SRCS_DIR}/csrc/elementwise/fused_rotary_emb.cu"
      "${SGLANG_KERNELS_SRCS_DIR}/csrc/moe/kimi_k2_moe_fused_gate.cu"
      "${SGLANG_KERNELS_SRCS_DIR}/csrc/moe/fused_qknorm_rope_kernel.cu"
      "${SGLANG_KERNELS_SRCS_DIR}/csrc/moe/moe_topk_sigmoid_kernels.cu"
      "${SGLANG_KERNELS_SRCS_DIR}/csrc/mamba/causal_conv1d.cu"
      "${SGLANG_KERNELS_SRCS_DIR}/jit_kernels/silu_and_mul_masked_post_quant.cu")

  set_gencode_flags_for_srcs(
    SRCS "${MCOPLIB_SGLANG_KERNEL_SRC}"
    CUDA_ARCHS "${CUDA_ARCHS}")

  # Track the device-only loop, which is absent from the host depfile.
  set_property(SOURCE "${SGLANG_KERNELS_SRCS_DIR}/csrc/attention/sparse_mla_q8kv8_prefill.cu"
    APPEND PROPERTY OBJECT_DEPENDS
    "${SGLANG_KERNELS_SRCS_DIR}/csrc/attention/sparse_mla_q8kv8_mid_tile_loop.inl")

  # Preserve the validated fusion arithmetic environment.
  foreach(DSV4_WO_A_SOURCE fused_wo_a_int8.cu)
    set_property(SOURCE "${SGLANG_KERNELS_SRCS_DIR}/csrc/gemm/${DSV4_WO_A_SOURCE}"
      APPEND PROPERTY COMPILE_OPTIONS "--prec-div=true" "--ftz=false")
    if(DEFINED ENV{MACA_PATH})
      set_property(SOURCE "${SGLANG_KERNELS_SRCS_DIR}/csrc/gemm/${DSV4_WO_A_SOURCE}"
        APPEND PROPERTY COMPILE_OPTIONS "-Xdevice=-fno-fast-math" "-Xdevice=-ffp-contract=fast")
    endif()
  endforeach()

  define_gpu_extension_target(
    sgl_kernel
    DESTINATION mcoplib
    LANGUAGE ${MCOPLIB_GPU_LANG}
    SOURCES ${MCOPLIB_SGLANG_KERNEL_SRC}
    #COMPILE_FLAGS ${MCOPLIB_GPU_FLAGS}
    ARCHITECTURES ${VLLM_GPU_ARCHES}
    INCLUDE_DIRECTORIES ${SGLANG_KERNELS_SRCS_DIR}/include
    INCLUDE_DIRECTORIES ${SGLANG_KERNELS_SRCS_DIR}/csrc
    INCLUDE_DIRECTORIES $ENV{MACA_PATH}/include
    INCLUDE_DIRECTORIES ${SGLANG_KERNELS_SRCS_DIR}/csrc/fast_hadamard_transform)

  set_target_properties(sgl_kernel PROPERTIES PREFIX "" SUFFIX "${EXT_SUFFIX}")
  #添加编译参数
  target_compile_options(sgl_kernel PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:-O3 -std=c++17 -Xcompiler -fPIC -gencode=arch=compute_75,code=sm_75 -gencode=arch=compute_80,code=sm_80 -gencode=arch=compute_89,code=sm_89 -gencode=arch=compute_90,code=sm_90>
      $<$<COMPILE_LANGUAGE:CUDA>:--ptxas-options=-v --expt-relaxed-constexpr  -use-fast-math  -DTORCH_API_INCLUDE_EXTENSION_H >
      $<$<COMPILE_LANGUAGE:CUDA>: -DMCOPLIB_ENABLE_BF16 -DMCOPLIB_ENABLE_F16 -U__CUDA_NO_HALF2_OPERATORS__ -U__CUDA_NO_HALF_OPERATORS__ --offload-arch=xcore1000  --offload-arch=xcore1008 --offload-arch=xcore1500 --offload-arch=xcore1600>
  )


  ############sglang grouped_gemm_cuda##############
  set(MCOPLIB_SGLANG_GROUPED_GEMM_SRC
      "${SGLANG_KERNELS_SRCS_DIR}/csrc/moe/grouped_gemm.cpp"
      "${SGLANG_KERNELS_SRCS_DIR}/csrc/moe/grouped_gemm_cuda.cu"
  )

  set_gencode_flags_for_srcs(
    SRCS "${MCOPLIB_SGLANG_GROUPED_GEMM_SRC}"
    CUDA_ARCHS "${CUDA_ARCHS}")
  message(STATUS "Enabling mcoplib  grouped_gemm_cuda extension.")

  define_gpu_extension_target(
    sgl_grouped_gemm_cuda
    DESTINATION mcoplib
    LANGUAGE ${MCOPLIB_GPU_LANG}
    SOURCES ${MCOPLIB_SGLANG_GROUPED_GEMM_SRC}
    COMPILE_FLAGS ${MCOPLIB_GPU_FLAGS}
    ARCHITECTURES ${VLLM_GPU_ARCHES}
    INCLUDE_DIRECTORIES ${SGLANG_KERNELS_SRCS_DIR}/include
    INCLUDE_DIRECTORIES ${SGLANG_KERNELS_SRCS_DIR}/csrc)
  set_target_properties(sgl_grouped_gemm_cuda PROPERTIES PREFIX "" SUFFIX "${EXT_SUFFIX}")



  target_compile_options(sgl_grouped_gemm_cuda PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math --offload-arch=xcore1000  --offload-arch=xcore1008 --offload-arch=xcore1500 --offload-arch=xcore1600>
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-extended-lambda>
    $<$<COMPILE_LANGUAGE:CUDA>:-U__MACA_NO_HALF_OPERATORS__ -U__CUDA_NO_HALF2_OPERATORS__ -U__CUDA_NO_HALF_OPERATORS__ >
  )

endif()
