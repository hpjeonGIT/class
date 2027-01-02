# Linux fundamentals and nitty-gritties
- Summary and note for operating/architecting Linux and X11 over Linux workstation/cluster
  - Updated as of Sept 2026

## Some CLI commands
- findmnt
  - Gets information from /etc/fstab, /etc/mtab, /proc/self/mountinfo
  - Default shows tree view
  - `findmnt -l` # no tree view
  - `findmnt -t ext4` # ext4 only
  - `findmnt --fstab` # info from /etc/fstab
- lsblk
  - Lists Linux block devices
  - `lsblk -t` # tree view
  - `lsblk -a` # all
  - `lsblk -b` # in bytes
  - `lsblk -d` # no slave/sub-items
- timedatectl
  - Displays and manage the system clock, time zone, HW clock (RTC), and network time synchronization
- systemd-analyze
  - Inspects systemd boot performance, service dependencies, and unit-file correctness
```bash
$ systemd-analyze
Startup finished in 7.240s (firmware) + 2.467s (loader) + 2.240s (kernel) + 9.654s (userspace) = 21.602s 
graphical.target reached after 9.645s in userspace.
$ systemd-analyze time
Startup finished in 7.240s (firmware) + 2.467s (loader) + 2.240s (kernel) + 9.654s (userspace) = 21.602s 
graphical.target reached after 9.645s in userspace.
$ systemd-analyze blame
5.460s NetworkManager-wait-online.service
3.883s plymouth-quit-wait.service
2.059s thermald.service
1.610s NetworkManager.service
1.275s snap.docker.nvidia-container-toolkit.service
1.011s snapd.seeded.service
 923ms snapd.service
 854ms snapd.apparmor.service
 418ms dev-loop58.device
...
$ systemd-analyze critical-chain
The time when unit became active or started is printed after the "@" character.
The time the unit took to start is printed after the "+" character.

graphical.target @9.645s
└─multi-user.target @9.645s
  └─kerneloops.service @9.630s +14ms
    └─network-online.target @9.621s
      └─NetworkManager-wait-online.service @4.160s +5.460s
        └─NetworkManager.service @2.542s +1.610s
          └─dbus.service @2.467s +63ms
            └─basic.target @2.461s
              └─sockets.target @2.461s
                └─snapd.socket @2.460s +631us
                  └─sysinit.target @2.448s
...
```  
- maas
  - Canonical's Metal As A Service bare-metal server management
  - Automates bare metal servers on HW level (BMC, PXE, ...)
- cloud-init
  - Provides a mechanism for cloud instance initialization. Automates server configuration on OS level
  - Similar to docker while config file is YAML
  - `cloud-init status --long`
- mokutil
  - Machine Owner Keys (MOK) utility in UEFI Secure Boot
```bash
  $ mokutil --version
0.6.0
$ mokutil --sb-state
SecureBoot disabled
Platform is in Setup Mode
$ mokutil --list-enrolled
[key 1]
SHA1 Fingerprint: ...76:a0:92:...
Certificate:
    Data:
        Version: 3 (0x2)
        Serial Number:
...        
```
- dig
  - Querying Domain Name System servers
```bash
$ dig google.com

; <<>> DiG 9.18.39-0ubuntu0.24.04.9-Ubuntu <<>> google.com
;; global options: +cmd
;; Got answer:
;; ->>HEADER<<- opcode: QUERY, status: NOERROR, id: 64482
;; flags: qr rd ra; QUERY: 1, ANSWER: 1, AUTHORITY: 0, ADDITIONAL: 1

;; OPT PSEUDOSECTION:
; EDNS: version: 0, flags:; udp: 65494
;; QUESTION SECTION:
;google.com.			IN	A

;; ANSWER SECTION:
google.com.		225	IN	A	142.250.217.14

;; Query time: 0 msec
;; SERVER: 127.0.0.53#53(127.0.0.53) (UDP)
;; WHEN: Wed Dec 30 14:13:33 EST 2026
;; MSG SIZE  rcvd: 55

$ dig +short google.com
142.250.217.14
$ dig +noall +answer google.com
google.com.		152	IN	A	142.250.217.14
$ dig google.com +trace

; <<>> DiG 9.18.39-0ubuntu0.24.04.9-Ubuntu <<>> google.com +trace
;; global options: +cmd
.			432176	IN	NS	l.root-servers.net.
.			432176	IN	NS	m.root-servers.net.
.			432176	IN	NS	a.root-servers.net.
...
```
- stress-ng
  - A tool to load and stress a computer system
```bash
$ stress-ng --cpu 4 --timeout 10 # 4cpus for 10 sec
stress-ng: info:  [19793] setting to a 10 secs run per stressor
stress-ng: info:  [19793] dispatching hogs: 4 cpu
stress-ng: info:  [19793] skipped: 0
stress-ng: info:  [19793] passed: 4: cpu (4)
stress-ng: info:  [19793] failed: 0
stress-ng: info:  [19793] metrics untrustworthy: 0
stress-ng: info:  [19793] successful run completed in 10.01 secs
$ stress-ng --cpu 0 --timeout 10s #  all cpus
stress-ng: info:  [19988] setting to a 10 secs run per stressor
stress-ng: info:  [19988] dispatching hogs: 8 cpu
stress-ng: info:  [19988] skipped: 0
stress-ng: info:  [19988] passed: 8: cpu (8)
stress-ng: info:  [19988] failed: 0
stress-ng: info:  [19988] metrics untrustworthy: 0
stress-ng: info:  [19988] successful run completed in 10.01 secs
```
- ip
```bash
$ ip -br addr
lo               UNKNOWN        127.0.0.1/8 ::1/128 
enp4s0           DOWN           
wlp3s0           UP             192.168.1.13/24 
...
docker0          DOWN           172.17.0.1/16 
$ ip -br addr show wlp3s0
wlp3s0           UP             192.168.1.13/24 
...
$ ip route
default via 192.168.1.1 dev wlp3s0 proto dhcp src 192.168.1.13 metric 600 
172.17.0.0/16 dev docker0 proto kernel scope link src 172.17.0.1 linkdown 
172.18.0.0/16 dev br-790f1b3a80b1 proto kernel scope link src 172.18.0.1 linkdown 
192.168.1.0/24 dev wlp3s0 proto kernel scope link src 192.168.1.13 metric 600 x
$ ip neigh show dev wlp3s0
192.168.1.1 lladdr ... REACHABLE 
192.168.1.177 lladdr ... STALE 
... lladdr ... router REACHABLE 
... lladdr ... router REACHABLE 
... lladdr ... STALE 
... lladdr ... router STALE 
```  
- ipcalc
  - Caculates network details from an IPv4 address and subnet  prefix
```bash
$ ipcalc 192.168.1.13/24
Address:   192.168.1.13         11000000.10101000.00000001. 00001101
Netmask:   255.255.255.0 = 24   11111111.11111111.11111111. 00000000
Wildcard:  0.0.0.255            00000000.00000000.00000000. 11111111
=>
Network:   192.168.1.0/24       11000000.10101000.00000001. 00000000
HostMin:   192.168.1.1          11000000.10101000.00000001. 00000001
HostMax:   192.168.1.254        11000000.10101000.00000001. 11111110
Broadcast: 192.168.1.255        11000000.10101000.00000001. 11111111
Hosts/Net: 254                   Class C, Private Internet
```

## Systemd comand line utilities
- systemctl
- journalctl
- systemd-analyze
- systemd-run
- loginctl
- networkctl # Not found in RHEL package?
- timedatectl
- localectl
- hostnamectl
- coredumpctl
- resolvectl
 
## Run level: mode of operation that implements Unix System V-style initialization
- Ref: https://www.cyberciti.biz/tips/linux-changing-run-levels.html
- Each runlevel is configured at /etc/rc0.d, rc1.d, rc2.d, rc3.d, rc4.d, rc5.d, rc6.d
  - Each symbolic link starting with 'S*' means starting process
  - Each symbolic link starting with 'K*' means killing process
- Runlevel 0
  - `sudo init 0` # shutdown/halt
  - Systemd targets: runlevel0.target, poweroff.target
- Runlevel 1
  - `sudo init 1` # single user mode
  - Systemd targets: runlevel1.target, rescue.target
- Runlevel 2
  - `sudo init 2` # multi user without networking
  - Systemd targets: runlevel2.target, multi-user.target
- Runlevel 3
  - `sudo init 3` # multi user with networking. an alias of `sudo systemctl isolate multi-user.target`
  - Systemd targets: runlevel3.target, multi-user.target
- Runlevel 4 # user-definable
  - Systemd targets: runlevel4.target, multi-user.target
  - https://www.thegeekyway.com/runlevels-and-rc-d-scripts/
- Runlevel 5 # multiple user mode undere GUI - standard for most Linux-based system
  - Systemd targets: runlevel5.target, graphical.target
- Runlevel 6 # reboot
  - Systemd targets: runlevel6.target, reboot.target
- Related command:
```bash
$ runlevel
N 5
$ who -r
         run-level 5  2026-08-13 16:23  
$ systemctl get-default
graphical.target
```
- Installing CUDA driver after OS kernel update
  - `sudo yum update -y` # including kernel update
  - `sudo reboot`
  - When reboots, GUI will be broken
  - ssh to the server/workstation or ctrl+alt+backspace or ctrl+alt+F2 for CLI login
  - `sudo init 3` # Disable GUI
  - `sudo sh ./Nvidia-driver-XXXX.sh` # Re-install CUDA driver

## Boot target
- Types
  - graphical.target
  - multi-user.target
  - rescue.target
  - emergency.target
  - poweroff.target
  - reboot.target
- layered targets: sysinit.target -> basic.target -> multi-user.target -> graphical.target
- checking the current default target: systemctl get-default
- set to no GUI: `sudo systemctl set-default multi-user.target` # server mode
- enable GUI: `sudo systemctl set-default graphical.target`     # most of workstations
- without rebooting:
    - `sudo systemctl isolate multi-user.target`
    - `sudo systemctl isolate graphical.target`

## What is flatpak
- universal sw packaging and deployment system for Linux
- sandboxed system. not yum nor dnf
- no sudo. rootless per-user installation
```bash
flatpak install flathub org.gimp.GIMP
flatpak search gimp
flatpak run org.gimp.GIMP
flatpak list --app
```

## RDP for Rocky8 and mobaxterm
- Steps:
  - sudo dnf install xrdp             
  - sudo systemctl start xrdp
  - sudo systemctl enable xrdp
  - sudo firewall-cmd --add-port=3389/tcp --permanent
  - sudo firewall-cmd --reload
  - At mobaXterm, make a new RDP session - it conflicts with X11 at seat0. wayland doesn't support xrdp
  - xrdp vs gnome-remote-desktop
  - Mobaxterm doesn't support native wayland yet (Sept 2026)

## What is Active Directory?
- Active directory
  - by logical components
      1. Forest
      2. Tree
      3. Domain
      4. Organization Unit (OU)
      5. Objects
  - by physical components
      1. Domain contollers (DC)
      2. Global Catalog (GC)
      3. Sites
  - Core services
      1. LDAP: query directory info, search users/groups, update attributes
      2. Kerberos: authentication, single sign-on (SSO), ticket management
      3. DNS: locating domain controllers, locating kerberos services, service discovery
  - Administrative components
      1. Group Policies (GPOs)
      2. Security Groups
- How LDAP works with Active Directory

## Using Addr2line
- addr2line -e ./a.out -s <mem_addr> # find mem_addr from from objdump
- addr2line -e ./a.out -a <mem_addr>
- addr2line -e ./a.out -p <mem_addr>
- addr2line -e ./a.out --functions --demangle 0000000000401346
- addr2line -e ./a.out -f -C -p  0000000000401346
  - main at /home/ASC.LOCAL/bxj670/HW/cpp/time3.cpp:7
  - find memory address using `nm ./a.out |grep func_name` or backtrace within gdb
  - Look for the ip (Instruction Pointer) or pc (Program Counter) address.
 
## Avahi-daemon
- Zero-configuration networking like Bonjour in Apple
- Allows the machine to connect to devices using a `.local` name instead of remembering IP address
  - Instead of `ssh xx.yy.zz.qq`, `ssh serverB.local` works

## Debugging Format
- DWARF3, DWARF4, ...
- https://dwarfstd.org/dwarf4std.html
- 2014 LLVM Developer's meeting: "Debug Info Tutorial"
  - https://youtu.be/_wqX9H2A66M?si=f5OoFizjb1HvFoMF
  - What is DWARF then?
    - Standard for how to encode program structure, line, columns, variable
    - Permissive standard with vendor extensions
  - DWARF Vaguaries
     - DWARF consumers not generalized because they've only seen output from one tool (GDB works great with GCC's DWARF output)
     - is_stmt - a line table feature "indicating that the current instruction is a recommended breakpoint location" - omitting this caused GDB to do ... strange things
  - DWARF structure
    - debug_info: source construct description (functions, types, namespaces, etc)
    - debug_line: instruction -> source line mapping
    - Use llvm-dwarfdump and similar tools to examine this data in object and executable files
    - We skip the details of debug_loc, debug_ranges, debug_string, debug_abbrev, ...
  - DWARF structure - info
    - Hierarchical tag + attribute format
    - Something like a binary XML?
    - Tab_subprogram[], AT_name(), AT_decl_file(), AT_decl_line(), AT_type(), AT_external(), ...
  - DWARF structure - line table
    - State machine & all that
    - In order to save disk space
```
Addr Line File Flags
---- ---- ---- ---------
0x00     1    1 
0x07     2    1 prologue_end
0x8e     3    1 
0x18     3    1 end_sequence
```
  - LLVM uses DIBuilder for debug_info    
- How DWARF works: Debug information entries
  - https://calabro.io/dwarf/die  

## How to use patch command
- `diff -u old.txt new.txt > patch_file`
- `patch -N -R -p0 < patch_file` # Testing patches
- `patch original_file < patch_file`
- Why we don't just over-write?
  - Only diffencs can be updated
  - Potential scenario:
    - `diff -u old new > patch_content`
    - Edit old file, adding some comments or something
    - Overwriting with new will lose those comments in old
    - `patch old < patch_content` will update the differences, keeping the comments made above

---------------------------------------------------------------------------

# X11 
- X11 will be replaced with Wayland

## Nitty-gritty on X11
- Ref: https://en.wikibooks.org/wiki/Guide_to_X11/Starting_Sessions
- xinit: X window system initializer
- startx
  - Initializes an X session
  - A shell script running xinit
  - May use $HOME/.xinitrc or /etc/X11/xinit/xinitrc or /etc/X11/xinit/xserverrc
- xwd: dumps an image of an X window
- Relative system variables
```bash
$ echo $XAUTHORITY
/run/user/1000/gdm/Xauthority
$ echo $DISPLAY
:1
```
- What is seat0?
  - Ref: https://wiki.archlinux.org/title/Xorg_multiseat
```bash
$ loginctl
SESSION  UID USER   SEAT  TTY  STATE  IDLE SINCE
      2 1000 hpjeon seat0 tty2 active no   -    

1 sessions listed.
$ loginctl list-seats
SEAT 
seat0

1 seats listed.
$ loginctl seat-status seat0
seat0
Sessions: *2
 Devices: n/a
         ├─/sys/devices/pci0000:00/0000:00:02.0/drm/card1
         │ [MASTER] drm:card1
         │ ├─/sys/devices/pci0000:00/0000:00:02.0/drm/card1/card1-DP-1
         │ │ [MASTER] drm:card1-DP-1
...         
         ├─/sys/devices/virtual/input/input17
         │ input:input17 "Veikk Stylus"
         ├─/sys/devices/virtual/input/input18
         │ input:input18 "Veikk Mouse"
         ├─/sys/devices/virtual/input/input19
         │ input:input19 "Veikk Keyboard"
         ├─/sys/devices/virtual/misc/kvm
         │ misc:kvm
         └─/sys/devices/virtual/misc/rfkill
           misc:rfkill
```
- How to find the owner of the magic cookie? 
  - Find display number like :0, :1, ... from xauth list
  - `ps aux |grep :10`
- `tmp/.X11-unix/X0`
  - Unix Domain Socket (UDS) for X11 display
  - https://unix.stackexchange.com/questions/196677/what-is-tmp-x11-unix
    - `man 7 socket`
    - https://www.geeksforgeeks.org/linux-unix/understanding-unix-sockets/ 
- How xauth works?
  - Manages authorization information using **magic cookie**
  - `xauth list`
- MIT-MAGIC-COOKIE-1
  - Ref: https://community.sap.com/t5/technology-blog-posts-by-members/use-of-magic-cookies-in-linux/ba-p/13880108
  - X11 authentication, creating a random secret value called a magic cookie
  - When cooki is correct, access is granted
  - The cookie is stored at ~/.Xauthority. Check by `echo $XAUTHORITY`
    - If ~/.Xauthority doesn't exist, /run/user/XXXX/gdm/Xauthority
  - How it works?
    - GDM or display manager creates a random cookie and stores at $Xauthority
    - when xterm or xlock runs, it reads cookie and sends it to the X server
    - If cookie is not accepted, `Invalid MIT-MAGIC-COOKEY-1 key` or `can't open display`
  - to see all cookies, `xauth list`
- Enabling GUI for root in a network-connected system
  - Adding MIT-MAGIC-COOKIE-1
    - `ssh -X serverA`
    - `xterm` # runs OK
    - `sudo xterm` # not working, saying wrong authentication
    - `xauth list` #
    - `xauth add hostname/unix:0 MIT-MAGIC-COOKIE-1 123456789`
    - `sudo xterm` # not working ? (Aug 2026)
  - Another approach
    - `echo $XAUTHORITY`
    - `sudo XAUTHORITY=/run/user/1929221304/gdm/Xauthority xterm` # this runs OK. Aug 2026 at Rocky8.10
  - Another method
    - `ssh -X serverA`
    - `echo $XAUTHORITY` # this is empty but '~/.Xauthority' is found
    - `sudo XAUTHORITY=/home/foo/.Xauthority xterm` works.
- what is /tmp/.X11-unix/X1024 ?    
  - Could be a left-over from XWayland
- XDG variables
  - XDG_DATA_DIRS
  - XDG_RUNTIME_DIR
  - XDG_SESSION_TYPE # x11 or wayland
  - XDG_CONFIG_DIRS  
- References:
  - https://medium.com/@bshreyasharma1/running-gui-applications-with-sudo-on-linux-by-sharing-xauth-cookies-48ea6e4c13fc
  - https://docs.citrix.com/en-us/linux-virtual-delivery-agent/current-release/configure/administration/others/xauthority.html
  - https://superuser.com/questions/1482471/xorg-x11-how-to-provide-cookie-based-access-to-x-server-using-xauth
  - https://packages.guix.gnu.org/packages/xauth/
  - https://goteleport.com/blog/_next/image/?url=%2Fblog%2F_next%2Fstatic%2Fmedia%2Fx11-forwarding-program.537e15a0.png&w=3840&q=75&dpl=31740931110
  - https://goteleport.com/blog/x11-forwarding?source=post_page-----70c239f02a2e---------------------------------------
  - https://medium.com/@nadzeya/ssh-x-forwarding-or-how-to-open-desktop-applications-on-linux-server-c198b00a6a55
  - https://medium.com/@saicoumar/configuring-x11-forwarding-over-ssh-1a5a21fc707b

## XDG (X Desktop Group)
- XDG_RUNTIME_DIR
  - temporary file for user isolation
  - specifications.freedesktop.org/basedir/latest
    - XDG_DATA_HOME
    - XDG_CONFIG_HOME
    - XDG_STATE_HOME
    - XDG_DATA_DIRS
    - XDG_CONFIG_DIRS
    - XDG_CACHE_HOME
- xfce vs gnome vs kde

## From x11 to Wayland
- Since ubuntu 25
- No more xterm or xeyes
- tigervnc not working anymore
- gnome-remote-desktop as rdp in MobaXterm?
- ssh -X or ssh -Y will not work natively on wayland
  - waypipe ssh server1
  - Xwayland runs in backend of wayland

---------------------------------------------------------------------------

# Linux log/error message

## Why there are so many different ways of logging?
- Due to the history of OS development
- Different layers of OS
- journalctl vs dmesg vs rsyslog (or syslog) (from Gemini)

Tool/system | Primary focus | Storage format
-----------|---------------|----------------
dmesg | HW, drivers, and early boot | In-memory kernel ring buffer
syslog(rsyslog) | Traditional system & app logs | Text files at /var/log/
journalctl | Modern, unified system & service logs | Indexed binary files

## journalctl
- journalctl is a part of systemd package
  - Specified to log for systemd service
  - May not need sudo access for read-only. start/stop/restart/enable/disable will need sudo
- Service problem: `journalctl -u <SERVICE> -b`
- Errors from current boot: `journalctl -b -p err`
- Follow logs live: `journalctl -u <SERVICE> -f`
- Kernel/hardware: `journalctl -k -b`

## dmesg 
- Needs sudo access mostly
- Quick look at current kernel messages: `dmesg -T`

## Traditional text logs
- `less /var/log/messages`
- `less /var/log/secure`
- Search a text log: `grep -i error /var/log/messages`
 
## SELinux/security auditing
- `ausearch -m AVC -ts recent`

## Potential scenario (from Gemini) - when OS crashes/hangs

### Checking boot history and final moments
1. List past boots: `journalctl --list-boots` to find the boot index right before the failure (often -1)
2. Inspect the end of the failed boot: `journalctl -b -1 -n 100 --no-pager` A clean shutdown usually shows "systemd" stopping units; an abrupt cut-off points to a crash, power loss, or lockup
3. Filter to errors in that boot: `journalctl -b -1 -p err --no-pager` or narrow to a time window with `--since` and `--until`
4. Check a specific unit: `journalctl -b -1 -u <service-name>` (such as sshd or nginx)

### Checking kernel, HW, and OOM evenets 
1. View recent or error lines with timestamps: `dmesg -T | tail -50` or `dmesg -T --level=err,warn` (or `dmesg -T | grep -iE 'error|fail|oom'`)
2. Look for specific failure patterns such as disk resets/IO erros: sda, sdb, nvme0, I/O error, "Out of Memory: Killed process"
3. Kernel messages inside of journalctl: `journalctl -k -b -1` pulls kernel logs tied to that specific boot
4. Watch out for two quirks: avoid `dmesg --clear` or with `--read-clear` and `dmesg -T` as they can affect evidences

###  Checking plain-text syslog files 
1. /var/log/syslog or /var/log/messages for general system and daemon messages
2. /var/log/kern.log for kernel messages
3. /var/log/auth.log for authentication and sudo events

---------------------------------------------------------------------------

# Docker

## Using docker without sudo
- `sudo groupadd docker`
- `sudo usermod -aG docker $USER`
- Logout/login again
- `newgrp docker`
- `docker run hello-world`
- If permission denied:
  - `sudo chown root:docker /var/run/docker.sock`

## Basic docker commands
- `docker run <image>` # creates a container using the given image then starts the container
- `docker start <container_id>` # runs a container
- `docker ps` # shows the list of currently running containers 
- `docker ps --all` # shows the history of containers
- `docker system prune` # cleans local cache
- `docker rm -f <containder_id>` # removes the container
- `docker image rm -rf <image>` # removes the image
- How to see the list of files in the image:
```bash
docker pull stagex/user-valgrind
docker create --name tmp stagex/user-valgrind
docker export tmp | tar -t
```

## Sample scenario - building a new image
- Target system: nvidia cuda + anaconda3 + cmake + valgrind + gcc on Ubuntu + openmpi
- Nvidia cuda and anaconda3 are from existing images
- gcc is from Ubuntu development OS (nvidia cuda runtime OS image)
- cmake and valgrind are installed using apt-get
- openmpi installed from source
- Steps:
    1. Using nvidia/cuda:13.2.0-runtime-ubuntu24.04 as the base image
        - base for cudart, runtime for NCCL, math libs, cuDNN. devel for runtime + header + dev tools
    2. Then CUDA/GCC are ready
    3. Install cmake and valgrind using apt-get
    4. Install openmpi from source. This will need gdr-copy and ucx as well
    5. Add continuumio/anaconda3:latest into the new image, using multi-stage build
    6. Create a new image    
- Docker-compose is not recommended as each container stays separated    
- Dockerfile:
```dockerfile
FROM continuumio/anaconda3:latest AS conda_source
FROM nvidia/cuda:13.0.0-devel-ubuntu24.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      vim \
      cmake \
      valgrind \
      unzip \
      autoconf \
      automake \
      libtool \
      bash-completion \
      build-essential && \
    rm -rf /var/lib/apt/lists/*
COPY ARCHIVE/* /tmp/
RUN unzip /tmp/gdrcopy-2.7.zip -d /tmp/src && \
    cd /tmp/src/gdrcopy-2.7 &&   \
    make prefix=/opt/gdrcopy_2.7 CUDA=/usr/local/cuda lib exes && \
    make prefix=/opt/gdrcopy_2.7 lib_install exes_install  && \
    ldconfig && \
    rm -rf /tmp/src/gdrcopy-2.7
RUN tar xvf /tmp/ucx-1.23.0.tar.gz -C /tmp/src && \
    cd /tmp/src/ucx-1.23.0 && ./autogen.sh && \
    ./configure --prefix=/opt/ucx_1.23 \
    --with-gdrcopy=/opt/gdrcopy_2.7 --with-verbs=/usr/lib64 \
    --with-cuda=/usr/local/cuda --without-gda && \
    make -j 20 && make install 
RUN tar xvf /tmp/openmpi-5.0.10.tar.gz -C /tmp/src && \
    cd /tmp/src/openmpi-5.0.10 && ./configure \
    --prefix=/opt/openmpi_5.0.10 --with-cuda=/usr/local/cuda \
    --disable-silent-rules --enable-binaries --enable-shared \
    --enable-fast-install --with-devel-headers \
    --with-hwloc=internal \
    --with-platform=contrib/platform/optimized \
    --with-ucx=/opt/ucx_1.23 --enable-mpi1-compatibility \
    CC=gcc CXX=g++ F77=gfortran F90=gfortran && make -j 20 && make install    
# Copy the entire /opt/conda directory from Stage 1
COPY --from=conda_source /opt/conda /opt/conda   
# Add Conda to the system PATH and accept ToS
ENV PATH="/opt/conda/bin:$PATH"
ENV CONDA_PLUGINS_AUTO_ACCEPT_TOS=true
# Initialize conda for bash shells
RUN conda init bash    
WORKDIR /app
SHELL ["/bin/bash", "-c"]
```
- If IB switch is available, add knem/hcoll appropriately into openmpi configuration
- gdrcopy needs to be installed lib and exes only as kernel component is from host (?)
- Build command: `docker build -t devenv/ubuntu:latest .`
- Run command: `docker run -it --mount type=bind,src=/home/myAccount/,dst=/local/myAccount  devenv/ubuntu bash`

## How to share the created image among users or different servers/clusters
1. For offline usage
    - Export the image to a file: docker save my-new-image:latest | gzip > my-new-image.tar.gz
    - Loading the file to a docker image: docker load < my-new-image.tar.gz
2. Registration to Docker Hub
    - Tagging: docker tag my-new-image:latest mydockerAccount/my-new-image:latest
    - Pushing: docker push mydockerAccount/my-new-image:latest
3. Converting to Singularity/Apptainer
    - apptainer build my-new-image.sif docker-daemon://my-new-image:latest

---------------------------------------------------------------------------

# Linux network

## Netmask in ip setup
- Netmask 255.255.255.0 vs 255.255.255.192
- 255.255.255.0 = 11111111.11111111.11111111.00000000 => /24 => 24 of 1 and left-over as zero
  - one larger netwok with 254 hosts
- 255.255.255.192 = 11111111.11111111.11111111.11000000 => /26 => 26 of 1 and left-over as zero
  - four smaller networks, each with 62 hosts
  - 192.168.1.0/26, 192.168.1.64/26, 192.168.1.128/26, 192.168.1.192/26

## Asymmetric subnetting
- 192.168.1.101 couldn't reach 192.168.1.201
  - Found that 101 vs 201 had different netmask => Asymmetric subnetting
- 192.168.1.101 has /26. When it tries to reach 201, it will send packet to default gateway as it thinks 201 is outside of subnet
- 192.168.1.201 has /24. Now it tries to respond but it thinks 101 is inside of subnet, and ARPs directly to 101. So handshake fails

---------------------------------------------------------------------------

# Linux Signal

## How to use kill command
- kill is not a command to "terminate" processes
- It can terminate still but basically interrupts processes by sending a signal
- `kill -SIGINT <pid>` == `kill -2 <pid>`
- For the numbering of signals:
```bash
$ kill -l
 1) SIGHUP	 2) SIGINT	 3) SIGQUIT	 4) SIGILL	 5) SIGTRAP
 6) SIGABRT	 7) SIGBUS	 8) SIGFPE	 9) SIGKILL	10) SIGUSR1
11) SIGSEGV	12) SIGUSR2	13) SIGPIPE	14) SIGALRM	15) SIGTERM
16) SIGSTKFLT	17) SIGCHLD	18) SIGCONT	19) SIGSTOP	20) SIGTSTP
21) SIGTTIN	22) SIGTTOU	23) SIGURG	24) SIGXCPU	25) SIGXFSZ
26) SIGVTALRM	27) SIGPROF	28) SIGWINCH	29) SIGIO	30) SIGPWR
31) SIGSYS	34) SIGRTMIN	35) SIGRTMIN+1	36) SIGRTMIN+2	37) SIGRTMIN+3
38) SIGRTMIN+4	39) SIGRTMIN+5	40) SIGRTMIN+6	41) SIGRTMIN+7	42) SIGRTMIN+8
43) SIGRTMIN+9	44) SIGRTMIN+10	45) SIGRTMIN+11	46) SIGRTMIN+1247) SIGRTMIN+13
48) SIGRTMIN+14	49) SIGRTMIN+15	50) SIGRTMAX-14	51) SIGRTMAX-1352) SIGRTMAX-12
53) SIGRTMAX-11	54) SIGRTMAX-10	55) SIGRTMAX-9	56) SIGRTMAX-8	57) SIGRTMAX-7
58) SIGRTMAX-6	59) SIGRTMAX-5	60) SIGRTMAX-4	61) SIGRTMAX-3	62) SIGRTMAX-2
63) SIGRTMAX-1	64) SIGRTMAX	
```

## How to use trap
- Not a binary command but a shell built-in command
```bash
$ type trap
trap is a shell builtin
$ trap -l
 1) SIGHUP	 2) SIGINT	 3) SIGQUIT	 4) SIGILL	 5) SIGTRAP
 6) SIGABRT	 7) SIGBUS	 8) SIGFPE	 9) SIGKILL	10) SIGUSR1
11) SIGSEGV	12) SIGUSR2	13) SIGPIPE	14) SIGALRM	15) SIGTERM
16) SIGSTKFLT	17) SIGCHLD	18) SIGCONT	19) SIGSTOP	20) SIGTSTP
21) SIGTTIN	22) SIGTTOU	23) SIGURG	24) SIGXCPU	25) SIGXFSZ
26) SIGVTALRM	27) SIGPROF	28) SIGWINCH	29) SIGIO	30) SIGPWR
31) SIGSYS	34) SIGRTMIN	35) SIGRTMIN+1	36) SIGRTMIN+2	37) SIGRTMIN+3
38) SIGRTMIN+4	39) SIGRTMIN+5	40) SIGRTMIN+6	41) SIGRTMIN+7	42) SIGRTMIN+8
43) SIGRTMIN+9	44) SIGRTMIN+10	45) SIGRTMIN+11	46) SIGRTMIN+12	47) SIGRTMIN+13
48) SIGRTMIN+14	49) SIGRTMIN+15	50) SIGRTMAX-14	51) SIGRTMAX-13	52) SIGRTMAX-12
53) SIGRTMAX-11	54) SIGRTMAX-10	55) SIGRTMAX-9	56) SIGRTMAX-8	57) SIGRTMAX-7
58) SIGRTMAX-6	59) SIGRTMAX-5	60) SIGRTMAX-4	61) SIGRTMAX-3	62) SIGRTMAX-2
63) SIGRTMAX-1	64) SIGRTMAX	
```
- Cannot ignore SIGKILL

## When we need kill and trap
- kill is a sender while trap is a receiver
- trap command can be located within shell scripts, running cleanup tasks when appropriate signals are triggered
- In terminal 1, run a following script
```bash
#!/bin/bash
trap "echo Booh!" SIGINT SIGTERM
echo "pid is $$"
while :
do 
 a=1
done
```
- Demo:
```bash
$ bash ./test.sh 
pid is 74812
Booh!  ------> when SIGINT was sent      
Booh!  ------> when SIGTERM was sent
Killed ------> when SIGKILL was sent
```
- In terminal 2, send signals using kill command
```
$ kill -SIGINT 74812
$ kill -SIGTERM 74812
$ kill -SIGKILL 74812
```
- Note that SIGINT/SIGTERM doesn't terminate the script

---------------------------------------------------------------------------

# Binary/Hex Editor

## How/when to use a binary editor (from Gemini)
1. File Header Inspection & Corrupted File Repair
  - Every file format starts with specific "magic bytes" (signatures) that tell the operating system what the file is.
  - Identifying unknown files: If a file lacks an extension or won't open, opening it in GHex lets you read the first few bytes (e.g., 89 50 4E 47 for a PNG image or 25 50 44 46 for a PDF) to identify its true format.
  - Fixing corrupted headers: If a file's header gets damaged during a failed download or disk error, you can manually paste valid header bytes from a working file of the same type to make it readable again.
2. Reverse Engineering & Binary Patching
  - Software engineers and security researchers use GHex to examine compiled executables without needing the original source code.
  - Finding hardcoded strings: You can search the ASCII pane for error messages, URLs, or file paths embedded inside a compiled program.
  - Patching binaries: Developers sometimes alter specific bytes—such as changing a conditional jump instruction or tweaking a hardcoded limit—to test software behavior or bypass a broken check in legacy software.
3. Game Save Editing & Modding
  - In single-player PC gaming (especially older titles or indie games), save files are often stored as uncompressed binary data rather than plain text.
  - Modifying stats: Players open save files in GHex, search for the hexadecimal equivalent of their current in-game currency, health, or item count, and overwrite those bytes to increase the values.
  - Unlocking content: Toggling specific 00 bytes to 01 can often unlock hidden levels, characters, or debug menus.
4. Embedded Systems & Firmware Analysis
  - Hardware engineers working with microcontrollers, routers, or IoT devices use GHex to inspect raw firmware dumps and memory images.
  - Verifying memory layouts: Engineers check compiled .bin or .hex firmware files to ensure bootloaders, configuration tables, and application code sit at the exact memory offsets required by the hardware.
  - Extracting assets: You can locate and carve out embedded images, certificates, or configuration blocks stored inside monolithic firmware images.
5. Debugging Network Protocols & Custom File Formats
  - When writing software that communicates over raw TCP/UDP sockets or saves data in a custom binary format, standard logging often hides invisible characters.
  - Spotting off-by-one errors: GHex's built-in data conversion table (which translates highlighted bytes into signed/unsigned integers, floats, and binary) makes it easy to verify endianness (byte order) and catch misaligned data fields.
  - Checking control characters: It clearly displays non-printable characters like null terminators (00), carriage returns (0D), and line feeds (0A) that cause silent bugs in parsers.

## xxd
- CLI hex tool
- Ref: https://www.binarytranslator.ai/xxd-command/
```bash
$ more txt.txt 
hello world

$ xxd txt.txt 
00000000: 6865 6c6c 6f20 776f 726c 640a 0a         hello world..
```
- In hex, 68 -> h, 65 -> e, ... , 20 -> space, 0a -> line feed
- JPEG File signature : https://www.dev-toolbox.tech/tools/hex-editor/examples/jpeg-file-signature
  - JPEG magic bytes: FF D8 FF E0
  - Doesn't prove that the file is valid or safe though
```bash
$ xxd -l 16 AAA.jpg 
00000000: ffd8 ffe0 0010 4a46 4946 0001 0101 0048  ......JFIF.....H
$ xxd -l 16 XXX.jpg 
00000000: ffd8 ffe0 0010 4a46 4946 0001 0102 0076  ......JFIF.....v
--------->^^^^ ^^^^<-----------
```
- ELF (Executable and Linkable Format) magic bytes: 7F 45 4C 46
  - https://filesignature.org/elf
```bash
$ xxd -l 16 ./bin_write.o # object file from *.c
00000000: 7f45 4c46 0201 0100 0000 0000 0000 0000  .ELF............
$ xxd -l 16 ./a.out  # executable made from gcc
00000000: 7f45 4c46 0201 0100 0000 0000 0000 0000  .ELF............
--------->^^^^ ^^^^ <-------
```  

## hexdump
- Ref: https://opensource.com/article/19/8/dig-binary-files-hexdump
```bash
$ convert -size 1x1 canvas:black pixel.png
$ file pixel.png 
pixel.png: PNG image data, 1 x 1, 1-bit grayscale, non-interlaced
$ xxd pixel.png 
00000000: 8950 4e47 0d0a 1a0a 0000 000d 4948 4452  .PNG........IHDR
00000010: 0000 0001 0000 0001 0100 0000 0037 6ef9  .............7n.
00000020: 2400 0000 2063 4852 4d00 007a 2600 0080  $... cHRM..z&...
00000030: 8400 00fa 0000 0080 e800 0075 3000 00ea  ...........u0...
00000040: 6000 003a 9800 0017 709c ba51 3c00 0000  `..:....p..Q<...
00000050: 0262 4b47 4400 01dd 8a13 a400 0000 0774  .bKGD..........t
00000060: 494d 4507 ea0b 1b00 3205 16d9 d335 0000  IME.....2....5..
00000070: 000a 4944 4154 08d7 6360 0000 0002 0001  ..IDAT..c`......
00000080: e221 bc33 0000 0000 4945 4e44 ae42 6082  .!.3....IEND.B`.
$ hexdump --canonical pixel.png 
00000000  89 50 4e 47 0d 0a 1a 0a  00 00 00 0d 49 48 44 52  |.PNG........IHDR|
00000010  00 00 00 01 00 00 00 01  01 00 00 00 00 37 6e f9  |.............7n.|
00000020  24 00 00 00 20 63 48 52  4d 00 00 7a 26 00 00 80  |$... cHRM..z&...|
00000030  84 00 00 fa 00 00 00 80  e8 00 00 75 30 00 00 ea  |...........u0...|
00000040  60 00 00 3a 98 00 00 17  70 9c ba 51 3c 00 00 00  |`..:....p..Q<...|
00000050  02 62 4b 47 44 00 01 dd  8a 13 a4 00 00 00 07 74  |.bKGD..........t|
00000060  49 4d 45 07 ea 0b 1b 00  32 05 16 d9 d3 35 00 00  |IME.....2....5..|
00000070  00 0a 49 44 41 54 08 d7  63 60 00 00 00 02 00 01  |..IDAT..c`......|
00000080  e2 21 bc 33 00 00 00 00  49 45 4e 44 ae 42 60 82  |.!.3....IEND.B`.|
```
- PNG magic bytes: https://filesignature.org/png
  - 89 50 4E 47 0D 0A 1A 0A

## ghex
- writer.c
```c
#include <stdio.h>

int main(void) {
    int values[] = {10, 20, 30};
    int result[3];

    FILE *file = fopen("data.bin", "wb");
    if (file == NULL) return 1;
    fwrite(values, sizeof values[0], 3, file);
    fclose(file);
    return 0;
}
```
- reader.c
```c
#include <stdio.h>
int main(void) {
    int values[] = {10, 20, 30};
    int result[3];
    FILE *file = fopen("data.bin", "rb");
    if (file == NULL) return 1;
    size_t count = fread(result, sizeof result[0], 3, file);
    fclose(file);
    printf(" %d %d %d \n", result[0], result[1], result[2]);
    return 0;
}
```
- Demo:
```bash
$ ./writer.exe 
$ ./reader.exe 
 10 20 30 
$ hexdump --canonical data.bin
00000000  0a 00 00 00 14 00 00 00  1e 00 00 00              |............|
```
- Dex to Hex: 10-> 0xA, 20 -> 0x14, 30 -> 0x1E
- Now let's edit with ghex:
  -  Dex to Hex: 99 -> 0x63, 111 -> 0x6F, 12345 -> 0x3039

<img src="./ghex.png" height="50">

- Demo:
```bash
$ hexdump --canonical data.bin
00000000  63 00 00 00 6f 00 00 00  39 30 00 00              |c...o...90..|
0000000c
$ ./reader.exe 
 99 111 12345 
```

## ImHex
- https://github.com/WerWolv/ImHex
- Let's write a C code producing a binary file:
```c
#include <stdio.h>
#include <stdlib.h>
int main() {
  int x = 5;
  int v[3] = {9, 10, 11};
  FILE *f = fopen("test.bin","wb");
  size_t err;
  err = fwrite(&x, sizeof(int), 1, f);
  err = fwrite(v,  sizeof(int), 3, f);
  char c[5] = {'h','e','l','l','o'};
  err = fwrite(c,  sizeof(char), 5, f);
  fclose(f);
  return 0;
}  
```
- Open the test.bin using imhex or ghex:

<img src="./imhex.png" height="100">

- The value 5 is stored at 00-03. As `int` is 32bits or 4 bytes, it consumes 4 address cells. Note that 5 is stored at 00, not 03, as this is little-endian
- 09 is found at address 04
- 0A (which is 10 in decimal) at address 08
- As 4 int values (5,9,10,11) consume the first 64bit addresses, 'hello' is stored in the next address 00000010

## How to decode a binary format (From Gemini)
1. Hunt for the File Signature (Magic Bytes)
    - The very first few bytes of a file usually tell you exactly what format it is.
    - What to do: Look at the top-left hex values or the beginning of the ASCII text column.
    - Examples: 89 50 4E 47 translates to .PNG, 4D 5A translates to MZ (a Windows Executable), and PK indicates a .ZIP file.
    - Action: If you find a signature, look up the format specification online rather than trying to decode it manually from scratch.
2. Scan for Plain Text Strings
    - Many binary formats embed readable data inside them, such as usernames, asset paths, or configuration text.
    - What to do: Scroll through the ASCII column on the right or use the editor's Find function to search for known text strings.
    - Clue: Finding repeating words can give you a clue about what section of the file you are looking at (e.g., a list of image file names means a texture directory is nearby).
3. Use a Data Inspector for Numbers
    - Computers store numbers (integers, floats) as sequences of bytes, which look completely unreadable in ASCII.
    - What to do: Select a block of 2, 4, or 8 bytes and look at your editor's Data Inspector panel.
    - Clue: It will automatically translate those bytes into numbers. If you select 4 bytes and the inspector says 1024, you likely found a 32-bit integer. If the number is a massive, illogical fraction, it's probably not a float.
    - Watch the Endianness: Toggle between Little-Endian and Big-Endian in your editor's settings. If a number like 256 turns into 65,536 when flipped, you'll figure out which byte order the file structure uses.
4. Map the File Layout
    - Most custom binary files follow a strict structural template:
```
HEADER -> Magic bytes, version number, and file sizes
INDEX / TABLE OF CONTENTS -> Pointers to where data chunks start
DATA BLOCKS -> The actual content
```

### Decoding the format of Fortran binary file
- For the following fortran code:
```f90
Program test
implicit none
  integer*8 :: N = 10, i, j
  real*8 :: xx(10,3), tmp
  do i=1,N
    do j=1,3
      CALL RANDOM_NUMBER(tmp)
      xx(i,j) = tmp
    end do
  end do
  open(10, file="output_f90.bin", form="unformatted")
  open(20, file="output_f90.txt", form="formatted")
  write(10) "NumberOfPoints"; write(20,*) "NumberOfPoints"
  write(10) N ; write(20,*) N
  write(10) "NumberOfAxis" ; write(20,*) "NumberOfAxis"
  write(10) 3 ; write(20,*) 3
  write(10) "PositionData"; write(20,*) "PositionData"
  do i=1,N
     do j = 1,3
       write(10) xx(i,j); write(20,*) xx(i,j)
     end do
  end do
  close(10)  
  close(20)
End Program test
```
- This program generates output_f90.bin and output_f90.txt
  - Text file is for the reference
```bash
$ hexdump --canonical output_f90.bin 
00000000  0e 00 00 00 4e 75 6d 62  65 72 4f 66 50 6f 69 6e  |....NumberOfPoin|
00000010  74 73 0e 00 00 00 08 00  00 00 0a 00 00 00 00 00  |ts..............|
00000020  00 00 08 00 00 00 0c 00  00 00 4e 75 6d 62 65 72  |..........Number|
00000030  4f 66 41 78 69 73 0c 00  00 00 04 00 00 00 03 00  |OfAxis..........|
00000040  00 00 04 00 00 00 0c 00  00 00 50 6f 73 69 74 69  |..........Positi|
00000050  6f 6e 44 61 74 61 0c 00  00 00 08 00 00 00 78 6d  |onData........xm|
00000060  63 bf 37 5e d5 3f 08 00  00 00 08 00 00 00 e6 94  |c.7^.?..........|
00000070  27 46 1e f6 d8 3f 08 00  00 00 08 00 00 00 3e b8  |'F...?........>.|
```
- In the first hex line, the 4-byte leading record marker `0e 00 00 00` means 14 bytes, saying 14 bytes data will follow. Note that after the string of `NumberOfPoints`, 4-byte trailing record marker `0e 00 00 00` follows, confirming record integrity
- `08 00  00 00` in the second hex line is the 4-byte leading record marker, saying 8 bytes data will follow. Actually it contains `0a 00 00 00 00 00 00 00` which is 10 as 8 byte integer. `08 00 00 00` follows as the 4-byte trailing record marker
- In the third hex line, `0c 00  00 00` is the 4-byte leading record marker, showing 12 bytes string `NumberOfAxis`. `0c 00  00 00` follows as the 4-byte trailing record marker in the 4th hex line
- In the fourth hex line, `04 00 00 00` is the 4-byte leading record marker, showing 4bytes data will follow, which is `03 00 00 00`. After then 4-byte trailing record marker `04 00 00 00` follows
- In the fifth hex line, 4-byte leading marker `0c 00  00 00` says 12 bytes string will follow, which is `PositionData`. In the sixth line, the 4-byte trailing record marker `0c 00  00 00` follows
- In the sixth line, the 4-byte leading record maker `08 00 00 00` shows that 8 byte data will appear. `78 6d 63 bf 37 5e d5 3f` is the content while the next `08 00 00 00` is the trailing record marker. Then this format repeats until the end
```python
>>> import struct
>>> hex_value = "3fd55e37bf636d78" # note that binary file is the little endian
>>> value = struct.unpack(">d", bytes.fromhex(hex_value))[0]
>>> value
0.3338755959536779
```
  - This matches the value shown in the text file
- To read the above produced binary, a following fortran code might be used:
```f90
Program test
implicit none
  integer*8:: N
  integer*4:: dim
  real*8:: x
  character*14:: t1
  character*12:: t2
  open(10,file="output_f90.bin",form="unformatted", action="Read")
  read(10) t1
  print *, t1
  read(10) N
  print *, N
  read(10) t2
  print *, t2
  read(10) dim
  print *, dim
  read(10) t2
  print *, t2
  read(10) x
  print *, x
  close(10)  
end program test
```
- Demo:
```bash
$ ./freader.exe 
 NumberOfPoints
                   10
 NumberOfAxis
           3
 PositionData
  0.33387559595367788     
```

### Decoding C++ binary file 
- See a following code for writing C/C++ binary. Actually, writing bare binary in C/C++ is not recommended. Use common binary formats like VTK or HDF5 for portability
  - The most of code is from Gemini
```c++
#include<iostream>
#include<fstream>
#include<string>
#include<random>
int main() {
  std::mt19937 rng(std::random_device{}());
  std::uniform_real_distribution<double> dist(0.0, 1.0);  
  std::string fname = "data_cpp.bin";
  std::string hdr1 = "NumberOfPoints";
  std::string hdr2 = "NumberOfAxis";
  std::string hdr3 = "PositionData";
  long N = 10;
  int dim = 3;
  double x;
  std::ofstream outf(fname, std::ios::binary);
  if (!outf) { std::cerr << "Error opening file\n"; return 1; }
  size_t stext = hdr1.size();
  outf.write(reinterpret_cast<const char*>(&stext), sizeof(stext));
  outf.write(hdr1.data(),stext);
  outf.write(reinterpret_cast<const char*>(&N), sizeof(N));
  stext = hdr2.size();
  outf.write(reinterpret_cast<const char*>(&stext), sizeof(stext));
  outf.write(hdr2.data(),stext);
  outf.write(reinterpret_cast<const char*>(&dim), sizeof(dim));
  stext = hdr3.size();
  outf.write(reinterpret_cast<const char*>(&stext), sizeof(stext));
  outf.write(hdr3.data(),stext);
  for (int i=0 ; i<N*dim; i++) {
    x = dist(rng);
    outf.write(reinterpret_cast<const char*>(&x), sizeof(x));
  }
  outf.close();
  return 0;
}
```
- Demo:
```bash
$ xxd data_cpp.bin 
00000000: 0e00 0000 0000 0000 4e75 6d62 6572 4f66  ........NumberOf
00000010: 506f 696e 7473 0a00 0000 0000 0000 0c00  Points..........
00000020: 0000 0000 0000 4e75 6d62 6572 4f66 4178  ......NumberOfAx
00000030: 6973 0300 0000 0c00 0000 0000 0000 506f  is............Po
00000040: 7369 7469 6f6e 4461 7461 8ffb 9549 cf9b  sitionData...I..
00000050: 703f b941 b420 29af ef3f c23d 84ef 2d5e  p?.A. )..?.=..-^
00000060: b53f 78ed 18ef a2a1 ee3f fbe3 96e3 f2b6  .?x......?......
00000070: ea3f ab1f f6f6 2e95 e33f 3341 44b1 9162  .?.......?3AD..b
```
- Basically C/C++ binary is similar to Fortran binary, having 8-bytes leading record markers. However there is no trailing record marker after the written data
- Long, integer, float, double numbers are written without any record markers
  - This is why C/C++ binary is smaller than Fortran binary while they contain the same amount of data

### Reading Fortran binary in C++
- Let's read the fortran binary above in the C/C++ code
  - The most of code is from Gemini
```c++
#include <iostream>
#include <fstream>
#include <string>
#include <iomanip>
#include <cstdint>
int main() {
    std::ifstream file("output_f90.bin", std::ios::binary);
    if (!file) {
        std::cerr << "Error opening file.\n";
        return 1;
    }
    // As shown above, each data in Fortran binary has 4-byte leading/trailing record markers
    int32_t marker_start = 0;
    int32_t marker_end = 0;
    std::string text;
    // Reading NumberOfPoints
    {
    file.read(reinterpret_cast<char*>(&marker_start), sizeof(marker_start));
    text.resize(marker_start);
    file.read(reinterpret_cast<char*>(text.data()), marker_start);
    file.read(reinterpret_cast<char*>(&marker_end), sizeof(marker_end));
    if (marker_start != marker_end) {  std::cerr << "Record marker mismatch!\n"; return 1; }
    std::cout << "Just read : " <<  text << std::endl;
    }
    // Reading N
    {
    file.read(reinterpret_cast<char*>(&marker_start), sizeof(marker_start));
    long N;
    file.read(reinterpret_cast<char*>(&N), marker_start);
    file.read(reinterpret_cast<char*>(&marker_end), sizeof(marker_end));
    if (marker_start != marker_end) {  std::cerr << "Record marker mismatch!\n"; return 1; }
    std::cout << "Just read : " <<  N << std::endl;
    }
    // Reading NumberOfAxis
    {
    file.read(reinterpret_cast<char*>(&marker_start), sizeof(marker_start));
    text.resize(marker_start);
    file.read(reinterpret_cast<char*>(text.data()), marker_start);
    file.read(reinterpret_cast<char*>(&marker_end), sizeof(marker_end));
    if (marker_start != marker_end) {  std::cerr << "Record marker mismatch!\n"; return 1; }
    std::cout << "Just read : " <<  text << std::endl;
    }
    // Reading dim
    {
    file.read(reinterpret_cast<char*>(&marker_start), sizeof(marker_start));
    int dim;
    file.read(reinterpret_cast<char*>(&dim), marker_start);
    file.read(reinterpret_cast<char*>(&marker_end), sizeof(marker_end));
    if (marker_start != marker_end) {  std::cerr << "Record marker mismatch!\n"; return 1; }
    std::cout << "Just read : " <<  dim << std::endl;
    }
    // Reading PositionData
    {
    file.read(reinterpret_cast<char*>(&marker_start), sizeof(marker_start));
    text.resize(marker_start);
    file.read(reinterpret_cast<char*>(text.data()), marker_start);
    file.read(reinterpret_cast<char*>(&marker_end), sizeof(marker_end));
    if (marker_start != marker_end) {  std::cerr << "Record marker mismatch!\n"; return 1; }
    std::cout << "Just read : " <<  text << std::endl;
    }
    // Reading x
    {
    file.read(reinterpret_cast<char*>(&marker_start), sizeof(marker_start));
    double x;
    file.read(reinterpret_cast<char*>(&x), marker_start);
    file.read(reinterpret_cast<char*>(&marker_end), sizeof(marker_end));
    if (marker_start != marker_end) {  std::cerr << "Record marker mismatch!\n"; return 1; }
    std::cout << "Just read : " << std::setprecision(10) << x << std::endl;
    }
    return 0;
}
```
- Demo:
```bash
$ ./f_reader.exe 
Just read : NumberOfPoints
Just read : 10
Just read : NumberOfAxis
Just read : 3
Just read : PositionData
Just read : 0.333875596
```

### Writing Fortran binary in C++
- Let's write a C++ code, producing a fortran-binary compatible one
  - The most of code is from Gemini
```cpp
#include <iostream>
#include <fstream>
#include <string>
#include <cstdint>
int main() {
    std::ofstream out("new_f.bin", std::ios::binary);
    if (!out) {
        std::cerr << "Failed to open file.\n";
        return 1;
    }
    std::string txt;
    {
    txt.resize(14); txt = "NumberOfPoints";    
    int32_t byte_length = static_cast<int32_t>(txt.size());
    out.write(reinterpret_cast<const char*>(&byte_length), sizeof(byte_length));
    out.write(reinterpret_cast<const char*>(txt.data()), byte_length);
    out.write(reinterpret_cast<const char*>(&byte_length), sizeof(byte_length));
    }
    {
    long N=10;
    int32_t byte_length = static_cast<int32_t>(sizeof(N));
    out.write(reinterpret_cast<const char*>(&byte_length), sizeof(byte_length));
    out.write(reinterpret_cast<const char*>(&N), byte_length);
    out.write(reinterpret_cast<const char*>(&byte_length), sizeof(byte_length));
    }
    {
    txt.resize(12); txt = "NumberOfAxis";    
    int32_t byte_length = static_cast<int32_t>(txt.size());
    out.write(reinterpret_cast<const char*>(&byte_length), sizeof(byte_length));
    out.write(reinterpret_cast<const char*>(txt.data()), byte_length);
    out.write(reinterpret_cast<const char*>(&byte_length), sizeof(byte_length));
    }
    {
    int dim=3;
    int32_t byte_length = static_cast<int32_t>(sizeof(dim));
    out.write(reinterpret_cast<const char*>(&byte_length), sizeof(byte_length));
    out.write(reinterpret_cast<const char*>(&dim), byte_length);
    out.write(reinterpret_cast<const char*>(&byte_length), sizeof(byte_length));
    }
    {
    txt.resize(12); txt = "PositionData";    
    int32_t byte_length = static_cast<int32_t>(txt.size());
    out.write(reinterpret_cast<const char*>(&byte_length), sizeof(byte_length));
    out.write(reinterpret_cast<const char*>(txt.data()), byte_length);
    out.write(reinterpret_cast<const char*>(&byte_length), sizeof(byte_length));
    }
    {
    double x = 0.333875596;
    int32_t byte_length = static_cast<int32_t>(sizeof(x));
    out.write(reinterpret_cast<const char*>(&byte_length), sizeof(byte_length));
    out.write(reinterpret_cast<const char*>(&x), byte_length);
    out.write(reinterpret_cast<const char*>(&byte_length), sizeof(byte_length));
    }
    out.close();
    return 0;
}
```
- Demo:
```bash
$ xxd new_f.bin 
00000000: 0e00 0000 4e75 6d62 6572 4f66 506f 696e  ....NumberOfPoin
00000010: 7473 0e00 0000 0800 0000 0a00 0000 0000  ts..............
00000020: 0000 0800 0000 0c00 0000 4e75 6d62 6572  ..........Number
00000030: 4f66 4178 6973 0c00 0000 0400 0000 0300  OfAxis..........
00000040: 0000 0400 0000 0c00 0000 506f 7369 7469  ..........Positi
00000050: 6f6e 4461 7461 0c00 0000 0800 0000 1929  onData.........)
00000060: 70bf 375e d53f 0800 0000                 p.7^.?....
$ ./freader.exe 
 NumberOfPoints
                   10
 NumberOfAxis
           3
 PositionData
  0.33387559600000000     
```
