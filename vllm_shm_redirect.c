/*
 * vllm_shm_redirect.c
 *
 * LD_PRELOAD 共享库：将 /dev/shm 下的共享内存访问重定向到 VLLM_SHM_DIR。
 * 不修改 vLLM 源码，适用于容器 /dev/shm 只有 64MB 导致共享内存空间不足的场景。
 *
 * 环境变量：
 *   VLLM_SHM_DIR  重定向目标目录，默认 /tmp/vllm_shm
 *
 * 说明：
 *   除了文件读写（open/stat/unlink/...）之外，还重定向目录与 IPC 相关操作
 *   （mkdir/rmdir/mkfifo/opendir/chmod/chdir/bind/connect 等），否则像
 *   vllm-omni 的 SharedMemoryConnector 这类在 /dev/shm 下创建目录、FIFO、
 *   Unix Socket 的代码会出现“一半在真实 /dev/shm、一半在 VLLM_SHM_DIR”的
 *   不一致问题。
 */
#define _GNU_SOURCE
#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/statfs.h>
#include <sys/statvfs.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <sys/un.h>
#include <unistd.h>

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

typedef int (*open_fn_t)(const char *, int, ...);
typedef int (*openat_fn_t)(int, const char *, int, ...);
typedef int (*unlink_fn_t)(const char *);
typedef int (*unlinkat_fn_t)(int, const char *, int);
typedef int (*rmdir_fn_t)(const char *);
typedef int (*mkdir_fn_t)(const char *, mode_t);
typedef int (*mkdirat_fn_t)(int, const char *, mode_t);
typedef int (*mkfifo_fn_t)(const char *, mode_t);
typedef int (*mkfifoat_fn_t)(int, const char *, mode_t);
typedef int (*access_fn_t)(const char *, int);
typedef int (*faccessat_fn_t)(int, const char *, int, int);
typedef int (*stat_fn_t)(const char *, struct stat *);
typedef int (*fstatat_fn_t)(int, const char *, struct stat *, int);
typedef int (*statx_fn_t)(int, const char *, int, unsigned int, struct statx *);
typedef int (*statvfs_fn_t)(const char *, struct statvfs *);
typedef int (*statvfs64_fn_t)(const char *, struct statvfs64 *);
typedef int (*statfs_fn_t)(const char *, struct statfs *);
typedef int (*statfs64_fn_t)(const char *, struct statfs64 *);
typedef int (*rename_fn_t)(const char *, const char *);
typedef int (*renameat_fn_t)(int, const char *, int, const char *);
typedef int (*renameat2_fn_t)(int, const char *, int, const char *, unsigned int);
typedef int (*chmod_fn_t)(const char *, mode_t);
typedef int (*fchmodat_fn_t)(int, const char *, mode_t, int);
typedef int (*chdir_fn_t)(const char *);
typedef int (*truncate_fn_t)(const char *, off_t);
typedef int (*truncate64_fn_t)(const char *, off64_t);
typedef int (*bind_fn_t)(int, const struct sockaddr *, socklen_t);
typedef int (*connect_fn_t)(int, const struct sockaddr *, socklen_t);
typedef DIR *(*opendir_fn_t)(const char *);
typedef int (*xstat64_fn_t)(int, const char *, struct stat64 *);
typedef int (*fxstatat64_fn_t)(int, int, const char *, struct stat64 *, int);
typedef int (*xstat_fn_t)(int, const char *, struct stat *);
typedef int (*fxstatat_fn_t)(int, int, const char *, struct stat *, int);

static char g_shm_dir[PATH_MAX] = "/tmp/vllm_shm";
static pthread_once_t g_init_once = PTHREAD_ONCE_INIT;
static __thread int t_in_hook = 0;

static open_fn_t real_open = NULL;
static open_fn_t real_open64 = NULL;
static openat_fn_t real_openat = NULL;
static openat_fn_t real_openat64 = NULL;
static unlink_fn_t real_unlink = NULL;
static unlinkat_fn_t real_unlinkat = NULL;
static rmdir_fn_t real_rmdir = NULL;
static mkdir_fn_t real_mkdir = NULL;
static mkdirat_fn_t real_mkdirat = NULL;
static mkfifo_fn_t real_mkfifo = NULL;
static mkfifoat_fn_t real_mkfifoat = NULL;
static access_fn_t real_access = NULL;
static faccessat_fn_t real_faccessat = NULL;
static stat_fn_t real_stat = NULL;
static stat_fn_t real_lstat = NULL;
static fstatat_fn_t real_fstatat = NULL;
static statx_fn_t real_statx = NULL;
static statvfs_fn_t real_statvfs = NULL;
static statvfs64_fn_t real_statvfs64 = NULL;
static statfs_fn_t real_statfs = NULL;
static statfs64_fn_t real_statfs64 = NULL;
static rename_fn_t real_rename = NULL;
static renameat_fn_t real_renameat = NULL;
static renameat2_fn_t real_renameat2 = NULL;
static chmod_fn_t real_chmod = NULL;
static fchmodat_fn_t real_fchmodat = NULL;
static chdir_fn_t real_chdir = NULL;
static truncate_fn_t real_truncate = NULL;
static truncate64_fn_t real_truncate64 = NULL;
static bind_fn_t real_bind = NULL;
static connect_fn_t real_connect = NULL;
static opendir_fn_t real_opendir = NULL;
static xstat64_fn_t real___xstat64 = NULL;
static xstat64_fn_t real___lxstat64 = NULL;
static fxstatat64_fn_t real___fxstatat64 = NULL;
static xstat_fn_t real___xstat = NULL;
static xstat_fn_t real___lxstat = NULL;
static fxstatat_fn_t real___fxstatat = NULL;

static void mkdir_p(const char *path)
{
    char tmp[PATH_MAX];
    size_t len = strlen(path);
    if (len == 0 || len >= sizeof(tmp))
        return;
    memcpy(tmp, path, len + 1);
    while (len > 1 && tmp[len - 1] == '/')
        tmp[--len] = '\0';
    for (char *p = tmp + 1; *p; ++p) {
        if (*p == '/') {
            *p = '\0';
            /* 直接使用系统调用，避免初始化阶段重入本文件的 mkdir hook。 */
            (void)syscall(SYS_mkdirat, AT_FDCWD, tmp, 0700);
            *p = '/';
        }
    }
    (void)syscall(SYS_mkdirat, AT_FDCWD, tmp, 0700);
}

static void init_shm_dir(void)
{
    const char *dir = getenv("VLLM_SHM_DIR");
    if (dir == NULL || dir[0] == '\0')
        dir = "/tmp/vllm_shm";
    size_t len = strlen(dir);
    while (len > 1 && dir[len - 1] == '/')
        --len;
    if (len >= sizeof(g_shm_dir))
        len = sizeof(g_shm_dir) - 1;
    memcpy(g_shm_dir, dir, len);
    g_shm_dir[len] = '\0';
    mkdir_p(g_shm_dir);
}

static const char *redirect_dev_shm(const char *path, char *buf, size_t buf_size)
{
    if (path == NULL)
        return path;
    if (strcmp(path, "/dev/shm") == 0) {
        pthread_once(&g_init_once, init_shm_dir);
        if (strlen(g_shm_dir) < buf_size) {
            strcpy(buf, g_shm_dir);
            return buf;
        }
        return path;
    }
    if (strncmp(path, "/dev/shm/", 9) == 0) {
        pthread_once(&g_init_once, init_shm_dir);
        const char *rest = path + 9;
        int n = snprintf(buf, buf_size, "%s/%s", g_shm_dir, rest);
        if (n > 0 && (size_t)n < buf_size)
            return buf;
    }
    return path;
}

static int shm_name_to_path(const char *name, char *buf, size_t buf_size)
{
    if (name == NULL || name[0] == '\0') {
        errno = EINVAL;
        return -1;
    }
    pthread_once(&g_init_once, init_shm_dir);
    while (*name == '/')
        ++name;
    if (*name == '\0') {
        errno = EINVAL;
        return -1;
    }
    int n = snprintf(buf, buf_size, "%s/%s", g_shm_dir, name);
    if (n <= 0 || (size_t)n >= buf_size) {
        errno = ENAMETOOLONG;
        return -1;
    }
    return 0;
}

static open_fn_t get_real_open(void)
{
    if (real_open != NULL)
        return real_open;
    if (t_in_hook)
        return NULL;
    t_in_hook = 1;
    real_open = (open_fn_t)dlsym(RTLD_NEXT, "open");
    t_in_hook = 0;
    return real_open;
}

static open_fn_t get_real_open64(void)
{
    if (real_open64 != NULL)
        return real_open64;
    if (t_in_hook)
        return NULL;
    t_in_hook = 1;
    real_open64 = (open_fn_t)dlsym(RTLD_NEXT, "open64");
    t_in_hook = 0;
    if (real_open64 == NULL)
        real_open64 = get_real_open();
    return real_open64;
}

static openat_fn_t get_real_openat(void)
{
    if (real_openat != NULL)
        return real_openat;
    if (t_in_hook)
        return NULL;
    t_in_hook = 1;
    real_openat = (openat_fn_t)dlsym(RTLD_NEXT, "openat");
    t_in_hook = 0;
    return real_openat;
}

static openat_fn_t get_real_openat64(void)
{
    if (real_openat64 != NULL)
        return real_openat64;
    if (t_in_hook)
        return NULL;
    t_in_hook = 1;
    real_openat64 = (openat_fn_t)dlsym(RTLD_NEXT, "openat64");
    t_in_hook = 0;
    if (real_openat64 == NULL)
        real_openat64 = get_real_openat();
    return real_openat64;
}

#define DEFINE_GETTER(name, type)                    \
    static type get_real_##name(void)                \
    {                                                \
        if (real_##name != NULL)                     \
            return real_##name;                      \
        if (t_in_hook)                               \
            return NULL;                             \
        t_in_hook = 1;                               \
        real_##name = (type)dlsym(RTLD_NEXT, #name); \
        t_in_hook = 0;                               \
        return real_##name;                          \
    }

DEFINE_GETTER(unlink, unlink_fn_t)
DEFINE_GETTER(unlinkat, unlinkat_fn_t)
DEFINE_GETTER(rmdir, rmdir_fn_t)
DEFINE_GETTER(mkdir, mkdir_fn_t)
DEFINE_GETTER(mkdirat, mkdirat_fn_t)
DEFINE_GETTER(mkfifo, mkfifo_fn_t)
DEFINE_GETTER(mkfifoat, mkfifoat_fn_t)
DEFINE_GETTER(access, access_fn_t)
DEFINE_GETTER(faccessat, faccessat_fn_t)
DEFINE_GETTER(stat, stat_fn_t)
DEFINE_GETTER(lstat, stat_fn_t)
DEFINE_GETTER(fstatat, fstatat_fn_t)
DEFINE_GETTER(statx, statx_fn_t)
DEFINE_GETTER(statvfs, statvfs_fn_t)
DEFINE_GETTER(statvfs64, statvfs64_fn_t)
DEFINE_GETTER(statfs, statfs_fn_t)
DEFINE_GETTER(statfs64, statfs64_fn_t)
DEFINE_GETTER(rename, rename_fn_t)
DEFINE_GETTER(renameat, renameat_fn_t)
DEFINE_GETTER(renameat2, renameat2_fn_t)
DEFINE_GETTER(chmod, chmod_fn_t)
DEFINE_GETTER(fchmodat, fchmodat_fn_t)
DEFINE_GETTER(chdir, chdir_fn_t)
DEFINE_GETTER(truncate, truncate_fn_t)
DEFINE_GETTER(truncate64, truncate64_fn_t)
DEFINE_GETTER(bind, bind_fn_t)
DEFINE_GETTER(connect, connect_fn_t)
DEFINE_GETTER(opendir, opendir_fn_t)
DEFINE_GETTER(__xstat64, xstat64_fn_t)
DEFINE_GETTER(__lxstat64, xstat64_fn_t)
DEFINE_GETTER(__fxstatat64, fxstatat64_fn_t)
DEFINE_GETTER(__xstat, xstat_fn_t)
DEFINE_GETTER(__lxstat, xstat_fn_t)
DEFINE_GETTER(__fxstatat, fxstatat_fn_t)

int open(const char *path, int flags, ...)
{
    mode_t mode = 0;
    bool has_mode = (flags & (O_CREAT | O_TMPFILE)) != 0;
    if (has_mode) {
        va_list ap;
        va_start(ap, flags);
        mode = (mode_t)va_arg(ap, unsigned int);
        va_end(ap);
    }
    open_fn_t fn = get_real_open();
    char buf[PATH_MAX];
    const char *target = redirect_dev_shm(path, buf, sizeof(buf));
    if (fn == NULL) {
        if (has_mode)
            return (int)syscall(SYS_openat, AT_FDCWD, target, flags, mode);
        return (int)syscall(SYS_openat, AT_FDCWD, target, flags);
    }
    if (has_mode)
        return fn(target, flags, mode);
    return fn(target, flags);
}

int open64(const char *path, int flags, ...)
{
    mode_t mode = 0;
    bool has_mode = (flags & (O_CREAT | O_TMPFILE)) != 0;
    if (has_mode) {
        va_list ap;
        va_start(ap, flags);
        mode = (mode_t)va_arg(ap, unsigned int);
        va_end(ap);
    }
    open_fn_t fn = get_real_open64();
    char buf[PATH_MAX];
    const char *target = redirect_dev_shm(path, buf, sizeof(buf));
    if (fn == NULL) {
        if (has_mode)
            return (int)syscall(SYS_openat, AT_FDCWD, target, flags, mode);
        return (int)syscall(SYS_openat, AT_FDCWD, target, flags);
    }
    if (has_mode)
        return fn(target, flags, mode);
    return fn(target, flags);
}

int openat(int dirfd, const char *path, int flags, ...)
{
    mode_t mode = 0;
    bool has_mode = (flags & (O_CREAT | O_TMPFILE)) != 0;
    if (has_mode) {
        va_list ap;
        va_start(ap, flags);
        mode = (mode_t)va_arg(ap, unsigned int);
        va_end(ap);
    }
    openat_fn_t fn = get_real_openat();
    char buf[PATH_MAX];
    const char *target = redirect_dev_shm(path, buf, sizeof(buf));
    if (fn == NULL) {
        if (has_mode)
            return (int)syscall(SYS_openat, dirfd, target, flags, mode);
        return (int)syscall(SYS_openat, dirfd, target, flags);
    }
    if (has_mode)
        return fn(dirfd, target, flags, mode);
    return fn(dirfd, target, flags);
}

int openat64(int dirfd, const char *path, int flags, ...)
{
    mode_t mode = 0;
    bool has_mode = (flags & (O_CREAT | O_TMPFILE)) != 0;
    if (has_mode) {
        va_list ap;
        va_start(ap, flags);
        mode = (mode_t)va_arg(ap, unsigned int);
        va_end(ap);
    }
    openat_fn_t fn = get_real_openat64();
    char buf[PATH_MAX];
    const char *target = redirect_dev_shm(path, buf, sizeof(buf));
    if (fn == NULL) {
        if (has_mode)
            return (int)syscall(SYS_openat, dirfd, target, flags, mode);
        return (int)syscall(SYS_openat, dirfd, target, flags);
    }
    if (has_mode)
        return fn(dirfd, target, flags, mode);
    return fn(dirfd, target, flags);
}

int creat(const char *path, mode_t mode)
{
    return open(path, O_CREAT | O_WRONLY | O_TRUNC, mode);
}

int creat64(const char *path, mode_t mode)
{
    return open64(path, O_CREAT | O_WRONLY | O_TRUNC, mode);
}

int shm_open(const char *name, int oflag, mode_t mode)
{
    char target[PATH_MAX];
    if (shm_name_to_path(name, target, sizeof(target)) != 0)
        return -1;
    int flags = oflag | O_NOFOLLOW | O_CLOEXEC;
    open_fn_t fn = get_real_open();
    if (fn == NULL) {
        if (oflag & O_CREAT)
            return (int)syscall(SYS_openat, AT_FDCWD, target, flags, mode);
        return (int)syscall(SYS_openat, AT_FDCWD, target, flags);
    }
    if (oflag & O_CREAT)
        return fn(target, flags, mode);
    return fn(target, flags);
}

int shm_unlink(const char *name)
{
    char target[PATH_MAX];
    if (shm_name_to_path(name, target, sizeof(target)) != 0)
        return -1;
    unlink_fn_t fn = get_real_unlink();
    if (fn == NULL) {
        errno = ENOSYS;
        return -1;
    }
    return fn(target);
}

int unlink(const char *path)
{
    char buf[PATH_MAX];
    const char *target = redirect_dev_shm(path, buf, sizeof(buf));
    unlink_fn_t fn = get_real_unlink();
    if (fn == NULL) {
        errno = ENOSYS;
        return -1;
    }
    return fn(target);
}

int unlinkat(int dirfd, const char *path, int flags)
{
    char buf[PATH_MAX];
    const char *target = redirect_dev_shm(path, buf, sizeof(buf));
    unlinkat_fn_t fn = get_real_unlinkat();
    if (fn == NULL) {
        errno = ENOSYS;
        return -1;
    }
    return fn(dirfd, target, flags);
}

int rmdir(const char *path)
{
    char buf[PATH_MAX];
    const char *target = redirect_dev_shm(path, buf, sizeof(buf));
    rmdir_fn_t fn = get_real_rmdir();
    if (fn == NULL)
        return (int)syscall(SYS_unlinkat, AT_FDCWD, target, AT_REMOVEDIR);
    return fn(target);
}

int mkdir(const char *path, mode_t mode)
{
    char buf[PATH_MAX];
    const char *target = redirect_dev_shm(path, buf, sizeof(buf));
    mkdir_fn_t fn = get_real_mkdir();
    if (fn == NULL)
        return (int)syscall(SYS_mkdirat, AT_FDCWD, target, mode);
    return fn(target, mode);
}

int mkdirat(int dirfd, const char *path, mode_t mode)
{
    char buf[PATH_MAX];
    const char *target = redirect_dev_shm(path, buf, sizeof(buf));
    mkdirat_fn_t fn = get_real_mkdirat();
    if (fn == NULL)
        return (int)syscall(SYS_mkdirat, dirfd, target, mode);
    return fn(dirfd, target, mode);
}

int mkfifo(const char *path, mode_t mode)
{
    char buf[PATH_MAX];
    const char *target = redirect_dev_shm(path, buf, sizeof(buf));
    mkfifo_fn_t fn = get_real_mkfifo();
    if (fn == NULL)
        return (int)syscall(SYS_mknodat, AT_FDCWD, target, (mode_t)(mode | S_IFIFO), 0);
    return fn(target, mode);
}

int mkfifoat(int dirfd, const char *path, mode_t mode)
{
    char buf[PATH_MAX];
    const char *target = redirect_dev_shm(path, buf, sizeof(buf));
    mkfifoat_fn_t fn = get_real_mkfifoat();
    if (fn == NULL)
        return (int)syscall(SYS_mknodat, dirfd, target, (mode_t)(mode | S_IFIFO), 0);
    return fn(dirfd, target, mode);
}

DIR *opendir(const char *path)
{
    char buf[PATH_MAX];
    const char *target = redirect_dev_shm(path, buf, sizeof(buf));
    opendir_fn_t fn = get_real_opendir();
    if (fn == NULL) {
        errno = ENOSYS;
        return NULL;
    }
    return fn(target);
}

int access(const char *path, int mode)
{
    char buf[PATH_MAX];
    const char *target = redirect_dev_shm(path, buf, sizeof(buf));
    access_fn_t fn = get_real_access();
    if (fn == NULL) {
        errno = ENOSYS;
        return -1;
    }
    return fn(target, mode);
}

int faccessat(int dirfd, const char *path, int mode, int flags)
{
    char buf[PATH_MAX];
    const char *target = redirect_dev_shm(path, buf, sizeof(buf));
    faccessat_fn_t fn = get_real_faccessat();
    if (fn == NULL) {
        errno = ENOSYS;
        return -1;
    }
    return fn(dirfd, target, mode, flags);
}

int stat(const char *path, struct stat *buf)
{
    char tmp[PATH_MAX];
    const char *target = redirect_dev_shm(path, tmp, sizeof(tmp));
    stat_fn_t fn = get_real_stat();
    if (fn == NULL) {
        errno = ENOSYS;
        return -1;
    }
    return fn(target, buf);
}

int lstat(const char *path, struct stat *buf)
{
    char tmp[PATH_MAX];
    const char *target = redirect_dev_shm(path, tmp, sizeof(tmp));
    stat_fn_t fn = get_real_lstat();
    if (fn == NULL) {
        errno = ENOSYS;
        return -1;
    }
    return fn(target, buf);
}

int fstatat(int dirfd, const char *path, struct stat *buf, int flags)
{
    char tmp[PATH_MAX];
    const char *target = redirect_dev_shm(path, tmp, sizeof(tmp));
    fstatat_fn_t fn = get_real_fstatat();
    if (fn == NULL) {
        errno = ENOSYS;
        return -1;
    }
    return fn(dirfd, target, buf, flags);
}

int statx(int dirfd, const char *path, int flags, unsigned int mask, struct statx *buf)
{
    char tmp[PATH_MAX];
    const char *target = redirect_dev_shm(path, tmp, sizeof(tmp));
    statx_fn_t fn = get_real_statx();
    if (fn == NULL)
        return (int)syscall(SYS_statx, dirfd, target, flags, mask, buf);
    return fn(dirfd, target, flags, mask, buf);
}

int __xstat64(int ver, const char *path, struct stat64 *buf)
{
    char tmp[PATH_MAX];
    const char *target = redirect_dev_shm(path, tmp, sizeof(tmp));
    xstat64_fn_t fn = get_real___xstat64();
    if (fn == NULL) {
        errno = ENOSYS;
        return -1;
    }
    return fn(ver, target, buf);
}

int __lxstat64(int ver, const char *path, struct stat64 *buf)
{
    char tmp[PATH_MAX];
    const char *target = redirect_dev_shm(path, tmp, sizeof(tmp));
    xstat64_fn_t fn = get_real___lxstat64();
    if (fn == NULL) {
        errno = ENOSYS;
        return -1;
    }
    return fn(ver, target, buf);
}

int __fxstatat64(int ver, int dirfd, const char *path, struct stat64 *buf, int flags)
{
    char tmp[PATH_MAX];
    const char *target = redirect_dev_shm(path, tmp, sizeof(tmp));
    fxstatat64_fn_t fn = get_real___fxstatat64();
    if (fn == NULL) {
        errno = ENOSYS;
        return -1;
    }
    return fn(ver, dirfd, target, buf, flags);
}

int __xstat(int ver, const char *path, struct stat *buf)
{
    char tmp[PATH_MAX];
    const char *target = redirect_dev_shm(path, tmp, sizeof(tmp));
    xstat_fn_t fn = get_real___xstat();
    if (fn == NULL) {
        errno = ENOSYS;
        return -1;
    }
    return fn(ver, target, buf);
}

int __lxstat(int ver, const char *path, struct stat *buf)
{
    char tmp[PATH_MAX];
    const char *target = redirect_dev_shm(path, tmp, sizeof(tmp));
    xstat_fn_t fn = get_real___lxstat();
    if (fn == NULL) {
        errno = ENOSYS;
        return -1;
    }
    return fn(ver, target, buf);
}

int __fxstatat(int ver, int dirfd, const char *path, struct stat *buf, int flags)
{
    char tmp[PATH_MAX];
    const char *target = redirect_dev_shm(path, tmp, sizeof(tmp));
    fxstatat_fn_t fn = get_real___fxstatat();
    if (fn == NULL) {
        errno = ENOSYS;
        return -1;
    }
    return fn(ver, dirfd, target, buf, flags);
}

int statvfs(const char *path, struct statvfs *buf)
{
    char tmp[PATH_MAX];
    const char *target = redirect_dev_shm(path, tmp, sizeof(tmp));
    statvfs_fn_t fn = get_real_statvfs();
    if (fn == NULL) {
        errno = ENOSYS;
        return -1;
    }
    return fn(target, buf);
}

int statvfs64(const char *path, struct statvfs64 *buf)
{
    char tmp[PATH_MAX];
    const char *target = redirect_dev_shm(path, tmp, sizeof(tmp));
    statvfs64_fn_t fn = get_real_statvfs64();
    if (fn == NULL) {
        statvfs_fn_t fn2 = get_real_statvfs();
        if (fn2 != NULL)
            return fn2(target, (struct statvfs *)buf);
        errno = ENOSYS;
        return -1;
    }
    return fn(target, buf);
}

int statfs(const char *path, struct statfs *buf)
{
    char tmp[PATH_MAX];
    const char *target = redirect_dev_shm(path, tmp, sizeof(tmp));
    statfs_fn_t fn = get_real_statfs();
    if (fn == NULL) {
        errno = ENOSYS;
        return -1;
    }
    return fn(target, buf);
}

int statfs64(const char *path, struct statfs64 *buf)
{
    char tmp[PATH_MAX];
    const char *target = redirect_dev_shm(path, tmp, sizeof(tmp));
    statfs64_fn_t fn = get_real_statfs64();
    if (fn == NULL) {
        statfs_fn_t fn2 = get_real_statfs();
        if (fn2 != NULL)
            return fn2(target, (struct statfs *)buf);
        errno = ENOSYS;
        return -1;
    }
    return fn(target, buf);
}

int rename(const char *oldpath, const char *newpath)
{
    char oldbuf[PATH_MAX], newbuf[PATH_MAX];
    const char *oldtarget = redirect_dev_shm(oldpath, oldbuf, sizeof(oldbuf));
    const char *newtarget = redirect_dev_shm(newpath, newbuf, sizeof(newbuf));
    rename_fn_t fn = get_real_rename();
    if (fn == NULL) {
        errno = ENOSYS;
        return -1;
    }
    return fn(oldtarget, newtarget);
}

int renameat(int olddirfd, const char *oldpath, int newdirfd, const char *newpath)
{
    char oldbuf[PATH_MAX], newbuf[PATH_MAX];
    const char *oldtarget = redirect_dev_shm(oldpath, oldbuf, sizeof(oldbuf));
    const char *newtarget = redirect_dev_shm(newpath, newbuf, sizeof(newbuf));
    renameat_fn_t fn = get_real_renameat();
    if (fn == NULL) {
        errno = ENOSYS;
        return -1;
    }
    return fn(olddirfd, oldtarget, newdirfd, newtarget);
}

int renameat2(int olddirfd, const char *oldpath, int newdirfd, const char *newpath,
              unsigned int flags)
{
    char oldbuf[PATH_MAX], newbuf[PATH_MAX];
    const char *oldtarget = redirect_dev_shm(oldpath, oldbuf, sizeof(oldbuf));
    const char *newtarget = redirect_dev_shm(newpath, newbuf, sizeof(newbuf));
    renameat2_fn_t fn = get_real_renameat2();
    if (fn == NULL)
        return (int)syscall(SYS_renameat2, olddirfd, oldtarget, newdirfd, newtarget, flags);
    return fn(olddirfd, oldtarget, newdirfd, newtarget, flags);
}

int chmod(const char *path, mode_t mode)
{
    char buf[PATH_MAX];
    const char *target = redirect_dev_shm(path, buf, sizeof(buf));
    chmod_fn_t fn = get_real_chmod();
    if (fn == NULL)
        return (int)syscall(SYS_fchmodat, AT_FDCWD, target, mode, 0);
    return fn(target, mode);
}

int fchmodat(int dirfd, const char *path, mode_t mode, int flags)
{
    char buf[PATH_MAX];
    const char *target = redirect_dev_shm(path, buf, sizeof(buf));
    fchmodat_fn_t fn = get_real_fchmodat();
    if (fn == NULL)
        return (int)syscall(SYS_fchmodat, dirfd, target, mode, flags);
    return fn(dirfd, target, mode, flags);
}

int chdir(const char *path)
{
    char buf[PATH_MAX];
    const char *target = redirect_dev_shm(path, buf, sizeof(buf));
    chdir_fn_t fn = get_real_chdir();
    if (fn == NULL)
        return (int)syscall(SYS_chdir, target);
    return fn(target);
}

int truncate(const char *path, off_t length)
{
    char buf[PATH_MAX];
    const char *target = redirect_dev_shm(path, buf, sizeof(buf));
    truncate_fn_t fn = get_real_truncate();
    if (fn == NULL)
        return (int)syscall(SYS_truncate, target, length);
    return fn(target, length);
}

int truncate64(const char *path, off64_t length)
{
    char buf[PATH_MAX];
    const char *target = redirect_dev_shm(path, buf, sizeof(buf));
    truncate64_fn_t fn = get_real_truncate64();
    if (fn == NULL)
        return (int)syscall(SYS_truncate, target, (off_t)length);
    return fn(target, length);
}

/*
 * 将 AF_UNIX 地址中位于 /dev/shm 下的路径重定向到 VLLM_SHM_DIR。
 * 返回值：0 表示无需重定向；1 表示已写入 out/outlen；-1 表示失败。
 */
static int prepare_unix_addr(const struct sockaddr *addr, socklen_t addrlen,
                             struct sockaddr_un *out, socklen_t *outlen)
{
    if (addr == NULL || addrlen < (socklen_t)sizeof(sa_family_t))
        return 0;
    if (addr->sa_family != AF_UNIX)
        return 0;
    const struct sockaddr_un *un = (const struct sockaddr_un *)addr;
    size_t hdr = offsetof(struct sockaddr_un, sun_path);
    if ((size_t)addrlen <= hdr)
        return 0;
    size_t avail = (size_t)addrlen - hdr;
    if (avail > sizeof(un->sun_path))
        avail = sizeof(un->sun_path);
    if (avail == 0 || un->sun_path[0] == '\0')
        return 0; /* 抽象命名空间或空地址 */
    char path[sizeof(un->sun_path) + 1];
    size_t plen = strnlen(un->sun_path, avail);
    memcpy(path, un->sun_path, plen);
    path[plen] = '\0';
    if (strcmp(path, "/dev/shm") != 0 && strncmp(path, "/dev/shm/", 9) != 0)
        return 0;
    char buf[PATH_MAX];
    const char *target = redirect_dev_shm(path, buf, sizeof(buf));
    size_t tlen = strlen(target);
    if (tlen >= sizeof(out->sun_path)) {
        errno = ENAMETOOLONG;
        return -1;
    }
    memset(out, 0, sizeof(*out));
    out->sun_family = AF_UNIX;
    memcpy(out->sun_path, target, tlen + 1);
    *outlen = (socklen_t)(hdr + tlen + 1);
    return 1;
}

int bind(int sockfd, const struct sockaddr *addr, socklen_t addrlen)
{
    struct sockaddr_un alt;
    socklen_t altlen = 0;
    int r = prepare_unix_addr(addr, addrlen, &alt, &altlen);
    if (r < 0)
        return -1;
    bind_fn_t fn = get_real_bind();
    const struct sockaddr *a = r ? (const struct sockaddr *)&alt : addr;
    socklen_t l = r ? altlen : addrlen;
    if (fn == NULL)
        return (int)syscall(SYS_bind, sockfd, a, l);
    return fn(sockfd, a, l);
}

int connect(int sockfd, const struct sockaddr *addr, socklen_t addrlen)
{
    struct sockaddr_un alt;
    socklen_t altlen = 0;
    int r = prepare_unix_addr(addr, addrlen, &alt, &altlen);
    if (r < 0)
        return -1;
    connect_fn_t fn = get_real_connect();
    const struct sockaddr *a = r ? (const struct sockaddr *)&alt : addr;
    socklen_t l = r ? altlen : addrlen;
    if (fn == NULL)
        return (int)syscall(SYS_connect, sockfd, a, l);
    return fn(sockfd, a, l);
}
