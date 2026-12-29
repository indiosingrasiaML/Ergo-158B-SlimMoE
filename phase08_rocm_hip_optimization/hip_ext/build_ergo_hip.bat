@echo off
setlocal
set "EXT_DIR=%~dp0"
if "%EXT_DIR:~-1%"=="\" set "EXT_DIR=%EXT_DIR:~0,-1%"

if not defined PY_ROOT (
    for /f "delims=" %%I in ('python -c "import sys; print(sys.base_prefix)"') do set "PY_ROOT=%%I"
)
set "ROCM_CORE=%PY_ROOT%\Lib\site-packages\_rocm_sdk_core"

if not defined VCVARS (
    for /f "usebackq delims=" %%I in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do (
        set "VCVARS=%%I\VC\Auxiliary\Build\vcvars64.bat"
    )
)
if not exist "%VCVARS%" (
    echo [ERROR] Could not locate vcvars64.bat. Set VCVARS environment variable to your Visual Studio vcvars64.bat path.
    exit /b 1
)

call "%VCVARS%" > nul
set "HIP_PATH=%ROCM_CORE%"
set "ROCM_PATH=%ROCM_CORE%"
set "PATH=%ROCM_CORE%\bin;%ROCM_CORE%\lib\llvm\bin;%PATH%"
cd /d "%EXT_DIR%"

echo [1/3] Compiling ergo_mxfp4_kernels.hip (ROCm 7.14 Clang 23, --offload-arch=gfx1151)...
"%ROCM_CORE%\lib\llvm\bin\clang++.exe" -x hip --offload-arch=gfx1151 -O3 -std=c++17 -Xclang -fno-cuda-host-device-constexpr -D_DLL -D_MT -D__HIP_PLATFORM_AMD__ --rocm-path="%ROCM_CORE%" --rocm-device-lib-path="%ROCM_CORE%\lib\llvm\amdgcn\bitcode" -I"%ROCM_CORE%\include" -c ergo_mxfp4_kernels.hip -o ergo_mxfp4_kernels.obj
if errorlevel 1 exit /b 1

echo [2/3] Compiling ergo_mxfp4_bind.cpp (pure Python 3.12 C-API)...
cl.exe /nologo /O2 /MD /I"%PY_ROOT%\include" /c ergo_mxfp4_bind.cpp /Fo:ergo_mxfp4_bind.obj
if errorlevel 1 exit /b 1

echo [3/3] Linking ergo_hip_mxfp4.cp312-win_amd64.pyd...
link.exe /nologo /DLL /OUT:ergo_hip_mxfp4.cp312-win_amd64.pyd ergo_mxfp4_kernels.obj ergo_mxfp4_bind.obj /LIBPATH:"%ROCM_CORE%\lib" /LIBPATH:"%PY_ROOT%\libs" amdhip64.lib python312.lib
if errorlevel 1 exit /b 1

echo === BUILT ergo_hip_mxfp4.cp312-win_amd64.pyd SUCCESSFULLY ===
