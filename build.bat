@echo off
rem Build llm.exe with MSVC.  Finds Visual Studio through vswhere so it works
rem from a plain cmd/PowerShell prompt.
setlocal enabledelayedexpansion

if not exist build mkdir build

where cl >nul 2>nul
if errorlevel 1 (
    set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
    if not exist "!VSWHERE!" (
        echo [build] cl.exe not on PATH and vswhere.exe not found.
        exit /b 1
    )
    for /f "usebackq tokens=*" %%i in (`"!VSWHERE!" -latest -property installationPath`) do set "VSPATH=%%i"
    if not defined VSPATH (
        echo [build] Visual Studio installation not found.
        exit /b 1
    )
    call "!VSPATH!\VC\Auxiliary\Build\vcvars64.bat" >nul
)

cl /nologo /O2 /arch:AVX2 /fp:fast /openmp /W3 /MD ^
   /Fobuild\ /Fe:build\llm.exe ^
   src\tensor.c src\tokenizer.c src\model.c src\train.c src\sample.c src\main.c

if errorlevel 1 exit /b 1
echo [build] build\llm.exe
