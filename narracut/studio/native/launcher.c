// Keep AppKit in the SDK-linked host while uv manages Python and its packages.
#include <dlfcn.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

int main(int argc, char **argv) {
    char exe[PATH_MAX], python[PATH_MAX], library[PATH_MAX];
    uint32_t size = sizeof exe;
    if (_NSGetExecutablePath(exe, &size)) return 1;
    char *end = strrchr(exe, '/');
    if (!end) return 1;
    *end = '\0';
    if (chdir(exe) || chdir("../../..")) return 1;

    char path[PATH_MAX * 2];
    snprintf(path, sizeof path, "/opt/homebrew/bin:%s/.local/bin:/usr/local/bin:%s",
             getenv("HOME") ?: "", getenv("PATH") ?: "/usr/bin:/bin");
    setenv("PATH", path, 1);
    FILE *uv = popen("uv run --locked --extra studio python -c 'import sys,sysconfig as s,os; "
                     "print(sys.executable); print(os.path.join(s.get_config_var(\"LIBDIR\"),"
                     "s.get_config_var(\"LDLIBRARY\")))'", "r");
    if (!uv) return 1;
    int ok = fgets(python, sizeof python, uv) && fgets(library, sizeof library, uv);
    if (pclose(uv) || !ok) return 1;
    python[strcspn(python, "\n")] = 0;
    library[strcspn(library, "\n")] = 0;
    void *lib = dlopen(library, RTLD_NOW | RTLD_GLOBAL);
    if (!lib) { fprintf(stderr, "%s\n", dlerror()); return 1; }
    int (*start)(int, char **) = dlsym(lib, "Py_BytesMain");
    if (!start) return 1;
    setenv("__PYVENV_LAUNCHER__", python, 1);
    char **args = calloc(argc + 3, sizeof(char *));
    if (!args) return 1;
    args[0] = python;
    args[1] = "-m";
    args[2] = "narracut.studio.desktop";
    for (int i = 1; i < argc; ++i) args[i+2] = argv[i];
    return start(argc+2, args);
}
