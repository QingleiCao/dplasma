# This file should be "sourced" into your environment

# Show the executed command, but don't affect spawned shells
trap 'echo "# $BASH_COMMAND"' DEBUG # Show commands

echo "Loading environment"
if [[ -z "$SPACK_SETUP" || ! -e "$SPACK_SETUP" ]]; then
   echo Error! Environment variable \$SPACK_SETUP must point
   echo to a valid setup-env.sh Spack setup script.
   exit 1
fi
source $SPACK_SETUP
spack env activate dplasma

HIP=OFF
CUDA=OFF
if [ "$DEVICE" = "gpu_nvidia" ]; then
   spack load cuda
   CUDA=ON
elif [ "$DEVICE" = "gpu_amd" ];then
   HIP=ON
   # rocBLAS only ships Tensile kernels for some GPU architectures, and the
   # runner's ROCm may not cover its card (the Radeon VII, gfx906, is missing
   # from ROCm 6.4). Its first call then aborts with "Cannot read
   # .../TensileLibrary.dat ... for GPU arch", and the GPU preflight declares
   # the runner unusable. In that case, look in the cluster's spack trees for
   # the same rocBLAS version built for the card, and point rocBLAS at its
   # kernels: Tensile files only work with the rocBLAS version that produced
   # them. The newest matching tree wins, and a value set by the runner is kept.
   SPACK_TREES=/apps/spacks
   GPU_ARCH=$(grep -v -m1 -x gfx000 <<< "$(/opt/rocm/bin/rocm_agent_enumerator 2>/dev/null)" || true)
   ROCBLAS_VERSION=$(cut -d- -f1 /opt/rocm/.info/version 2>/dev/null || true)
   if [ -z "$ROCBLAS_TENSILE_LIBPATH" ] && [ -n "$GPU_ARCH" ] && [ -n "$ROCBLAS_VERSION" ] \
      && ! compgen -G "/opt/rocm/lib/rocblas/library/*$GPU_ARCH*" > /dev/null; then
      # Sorted by path, that is by tree date first, so the last match is the newest.
      for dir in $(printf '%s\n' \
                     $SPACK_TREES/*/opt/spack/*/rocblas-$ROCBLAS_VERSION-*/lib*/rocblas/library \
                     $SPACK_TREES/*/opt/spack/*/*/rocblas-$ROCBLAS_VERSION-*/lib*/rocblas/library | sort); do
         if compgen -G "$dir/*$GPU_ARCH*" > /dev/null; then
            export ROCBLAS_TENSILE_LIBPATH=$dir
         fi
      done
      if [ -n "$ROCBLAS_TENSILE_LIBPATH" ]; then
         echo "rocBLAS $ROCBLAS_VERSION has no $GPU_ARCH kernels; using $ROCBLAS_TENSILE_LIBPATH"
      else
         echo "rocBLAS $ROCBLAS_VERSION has no $GPU_ARCH kernels, and no rocBLAS $ROCBLAS_VERSION built for $GPU_ARCH was found under $SPACK_TREES"
      fi
   fi
fi

# Errors that mean the runner itself cannot execute GPU kernels, as opposed to a
# defect in the code under test. When the GPU preflight fails with one of these,
# the workflow skips the gpu tests instead of reporting them as failures.
export GPU_UNUSABLE_RE='TensileLibrary|hipErrorInvalidDeviceFunction|hipErrorNoDevice|hipErrorNoBinaryForGpu|no kernel image is available|CUBLAS_STATUS_ARCH_MISMATCH|no CUDA-capable device is detected|CUDA driver version is insufficient|forward compatibility was attempted'


# Disable RECURSIVE in CI tests until a real solution to https://github.com/ICLDisco/parsec/issues/548 is implemented
! read -d '' BUILD_CONFIG << EOF
        -G Ninja
        -DCMAKE_BUILD_TYPE=$BUILD_TYPE
        -DBUILD_SHARED_LIBS=$SHARED_TYPE
        -DMPIEXEC_PREFLAGS='--bind-to;none;--oversubscribe'
        -DCMAKE_INSTALL_PREFIX=$INSTALL_DIRECTORY
        -DDPLASMA_PRECISIONS=d
        -DPARSEC_HAVE_DEV_RECURSIVE_SUPPORT=OFF
        -DDPLASMA_GPU_WITH_CUDA=$CUDA
        -DDPLASMA_GPU_WITH_HIP=$HIP
EOF
export BUILD_CONFIG
