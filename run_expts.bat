@echo off

echo Activating Anaconda environment...
call C:\Anaconda3\Scripts\activate.bat C:\Anaconda3\envs\pytorchGenSynData

echo Setting environment variables...
set PATH=%PATH%;C:\Anaconda3\envs\pytorchGenSynData\Library\bin
@REM set CUBLAS_WORKSPACE_CONFIG=:16:8
@REM set OMP_NUM_THREADS=1
@REM set MKL_NUM_THREADS=1

echo Running 0 script...
start /wait cmd.exe /c "python main.py --rho_o_list "[0, 10, 1e2, 1e3, 1e4]" --dpctgan_sigma 2 --ctgan_G_lr 2e-4 --ctgan_D_lr 2e-4"
timeout /t 10
echo Running 1 script...
start /wait cmd.exe /c "python main.py --rho_o_list "[0, 10, 1e2, 1e3, 1e4]" --dpctgan_sigma 2.5 --ctgan_G_lr 2e-4 --ctgan_D_lr 2e-4"
timeout /t 10
echo Running 2 script...
start /wait cmd.exe /c "python main.py --rho_o_list "[0, 10, 1e2, 1e3, 1e4]" --dpctgan_sigma 2 --ctgan_G_lr 4e-4 --ctgan_D_lr 2e-4"
timeout /t 10
echo Running 3 script...
start /wait cmd.exe /c "python main.py --rho_o_list "[0, 10, 1e2, 1e3, 1e4]" --dpctgan_sigma 2.5 --ctgan_G_lr 4e-4 --ctgan_D_lr 2e-4"
timeout /t 10
echo Running 4 script...
start /wait cmd.exe /c "python main.py --rho_o_list "[0, 10, 1e2, 1e3, 1e4]" --dpctgan_sigma 2 --ctgan_G_lr 3e-4 --ctgan_D_lr 2e-4"
timeout /t 10
echo Running 5 script...
start /wait cmd.exe /c "python main.py --rho_o_list "[0, 10, 1e2, 1e3, 1e4]" --dpctgan_sigma 2.5 --ctgan_G_lr 3e-4 --ctgan_D_lr 2e-4"
timeout /t 10
echo Running 6 script...
start /wait cmd.exe /c "python main.py --rho_o_list "[0, 10, 1e2, 1e3, 1e4]" --dpctgan_sigma 2 --ctgan_G_lr 4e-4 --ctgan_D_lr 3e-4"
timeout /t 10
echo Running 7 script...
start /wait cmd.exe /c "python main.py --rho_o_list "[0, 10, 1e2, 1e3, 1e4]" --dpctgan_sigma 2.5 --ctgan_G_lr 4e-4 --ctgan_D_lr 3e-4"