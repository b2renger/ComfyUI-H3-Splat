@echo off
rem Rebuilds lib\gsplat\csrc.*.pyd (b2renger fork of ComfyUI-H3-Splat). See README.md here.
rem   build_windows.bat PYTHON_FOLDER [CUDA_FOLDER]   (PYTHON_FOLDER: the one that runs ComfyUI)
setlocal
set "PYDIR=%~1"
if "%PYDIR%"=="" goto usage
if not "%~2"=="" set "CUDA_HOME=%~2"
if "%CUDA_HOME%"=="" goto usage
if not exist "%CUDA_HOME%\bin\nvcc.exe" (echo No nvcc.exe in the CUDA folder given.& exit /b 2)
set "VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if not exist "%VCVARS%" set "VCVARS=C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
if not exist "%VCVARS%" (echo Visual Studio 2022 C++ build tools not found.& exit /b 2)
call "%VCVARS%" >nul || exit /b 11
set "CUDA_PATH=%CUDA_HOME%"
set "PATH=%CUDA_HOME%\bin;%PYDIR%;%PYDIR%\Scripts;%PATH%"
set DISTUTILS_USE_SDK=1
if "%MAX_JOBS%"=="" set MAX_JOBS=12
if "%TORCH_CUDA_ARCH_LIST%"=="" set "TORCH_CUDA_ARCH_LIST=8.6;8.9;12.0+PTX"
set "PACK=%~dp0..\.."
set "WORK=%TEMP%\h3splat_gsplat_build"
if exist "%WORK%" rmdir /s /q "%WORK%"
xcopy /e /i /q "%PACK%\lib\gsplat\cuda" "%WORK%\lib\gsplat\cuda" >nul || exit /b 12
copy /y "%~dp0setup.py" "%WORK%\setup.py" >nul || exit /b 12
cd /d "%WORK%"
"%PYDIR%\python.exe" setup.py build_ext --build-lib out --build-temp b || exit /b 13
copy /y out\gsplat\csrc*.pyd "%PACK%\lib\gsplat\" || exit /b 14
echo Built and copied into lib\gsplat.
exit /b 0
:usage
echo usage: build_windows.bat ^<python folder^> [^<CUDA toolkit folder^>]   (or set CUDA_HOME)
exit /b 2
