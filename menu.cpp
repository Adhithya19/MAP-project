#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>

using namespace std;

const char *demoImage = "pgm\\5.2.08.pgm";
const int inputClosed = -2147483647;

int readInteger(const string &prompt)
{
    int value;
    while (true)
    {
        cout << prompt;
        if (cin >> value)
            return value;
        if (cin.eof())
            return inputClosed;

        cout << "Enter a number.\n";
        cin.clear();
        cin.ignore(10000, '\n');
    }
}

int readChoice(const string &prompt, int minimum, int maximum)
{
    while (true)
    {
        int value = readInteger(prompt);
        if (value == inputClosed)
            return -1;
        if (value >= minimum && value <= maximum)
            return value;
        cout << "Choose a value from " << minimum << " to " << maximum << ".\n";
    }
}

int readKernel()
{
    while (true)
    {
        int kernel = readInteger("Kernel size (3, 7, or 15): ");
        if (kernel == inputClosed)
            return -1;
        if (kernel == 3 || kernel == 7 || kernel == 15)
            return kernel;
        cout << "Choose 3, 7, or 15.\n";
    }
}

int readThreads()
{
    while (true)
    {
        int threads = readInteger("Thread count (1, 2, 4, or 8): ");
        if (threads == inputClosed)
            return -1;
        if (threads == 1 || threads == 2 || threads == 4 || threads == 8)
            return threads;
        cout << "Choose 1, 2, 4, or 8.\n";
    }
}

int readTileSize()
{
    while (true)
    {
        int tile = readInteger("Tile size (8, 16, 32, 64, or 128): ");
        if (tile == inputClosed)
            return -1;
        if (tile == 8 || tile == 16 || tile == 32 || tile == 64 || tile == 128)
            return tile;
        cout << "Choose 8, 16, 32, 64, or 128.\n";
    }
}

void runCommand(const string &command)
{
    cout << "\nRunning: " << command << "\n\n";
    cout.flush();
    int result = system(command.c_str());
    if (result != 0)
        cout << "The program returned an error. Build the executables with benchmark.bat first.\n";
    cout << "\n";
}

string withOpenMPThreads(int threads, const string &command)
{
    ostringstream fullCommand;
    fullCommand << "set OMP_NUM_THREADS=" << threads << " && " << command;
    return fullCommand.str();
}

bool runSequential()
{
    cout << "\n1. Gaussian\n2. Sobel\n";
    int filterChoice = readChoice("Filter: ", 1, 2);
    if (filterChoice < 0)
        return false;

    int kernel = 3;
    const char *filter = "sobel";
    if (filterChoice == 1)
    {
        filter = "gaussian";
        kernel = readKernel();
        if (kernel < 0)
            return false;
    }

    ostringstream command;
    command << ".\\convolution.exe " << demoImage << " "
            << filter << " " << kernel;
    runCommand(command.str());
    return true;
}

bool runOpenMP()
{
    cout << "\n1. Gaussian\n2. Sobel\n";
    int filterChoice = readChoice("Filter: ", 1, 2);
    if (filterChoice < 0)
        return false;

    int kernel = 3;
    const char *filter = "sobel";
    if (filterChoice == 1)
    {
        filter = "gaussian";
        kernel = readKernel();
        if (kernel < 0)
            return false;
    }

    cout << "\n1. Static\n2. Dynamic\n";
    int scheduleChoice = readChoice("Schedule: ", 1, 2);
    if (scheduleChoice < 0)
        return false;
    int threads = readThreads();
    if (threads < 0)
        return false;

    ostringstream command;
    command << ".\\convolution_omp.exe " << demoImage << " "
            << filter << " " << kernel << " "
            << (scheduleChoice == 1 ? "static" : "dynamic");
    runCommand(withOpenMPThreads(threads, command.str()));
    return true;
}

bool runTiled()
{
    int kernel = readKernel();
    if (kernel < 0)
        return false;
    int tile = readTileSize();
    if (tile < 0)
        return false;
    int threads = readThreads();
    if (threads < 0)
        return false;

    ostringstream command;
    command << ".\\convolution_tiled.exe " << demoImage
            << " gaussian " << kernel << " " << tile;
    runCommand(withOpenMPThreads(threads, command.str()));
    return true;
}

bool runSeparable()
{
    int kernel = readKernel();
    if (kernel < 0)
        return false;
    int threads = readThreads();
    if (threads < 0)
        return false;

    ostringstream command;
    command << ".\\convolution_separable.exe " << demoImage
            << " gaussian " << kernel;
    runCommand(withOpenMPThreads(threads, command.str()));
    return true;
}

bool runVectorized()
{
    int kernel = readKernel();
    if (kernel < 0)
        return false;
    int threads = readThreads();
    if (threads < 0)
        return false;

    ostringstream command;
    command << ".\\convolution_vectorized.exe " << demoImage
            << " gaussian " << kernel;
    runCommand(withOpenMPThreads(threads, command.str()));
    return true;
}

bool runPthreads()
{
    int kernel = readKernel();
    if (kernel < 0)
        return false;
    int threads = readThreads();
    if (threads < 0)
        return false;

    ostringstream command;
    command << ".\\convolution_pthreads.exe " << demoImage
            << " gaussian " << kernel << " " << threads;
    runCommand(command.str());
    return true;
}

int main()
{
    while (true)
    {
        cout << "========================================\n"
             << "   MULTICORE 2D CONVOLUTION\n"
             << "========================================\n"
             << "1. Sequential\n"
             << "2. OpenMP\n"
             << "3. Tiled\n"
             << "4. Separable Gaussian\n"
             << "5. Vectorized SSE2\n"
             << "6. Pthreads\n"
             << "7. Exit\n";

        int choice = readChoice("Select option: ", 1, 7);
        if (choice < 0 || choice == 7)
            break;

        bool continueMenu = true;
        switch (choice)
        {
        case 1:
            continueMenu = runSequential();
            break;
        case 2:
            continueMenu = runOpenMP();
            break;
        case 3:
            continueMenu = runTiled();
            break;
        case 4:
            continueMenu = runSeparable();
            break;
        case 5:
            continueMenu = runVectorized();
            break;
        case 6:
            continueMenu = runPthreads();
            break;
        }

        if (!continueMenu)
            break;
    }

    return 0;
}
