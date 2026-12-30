# Udemy - Build a GPU Cluster for AI: Bare Metal to Training
- Instructor: Phuong Do

## Section 1: Why build, and the reference cluster

### 1. What you will build, and how this course works
- The reference cluster: quill
  - 4 gpu nodes which have 4 gpu cards = 4x4 = 16 GPUs total
- People
  - Mei: data scientist
  - You: GPU engineer
- The path through the course
  - Boot bench
  - Design
  - Cable, BMC
  - Install 
  - Configure 
  - GPU, Slurm
  - Prove
  - Train
  - Day2: issues, trouble-shooting

### 2. Cloud or your own machines: the cost question
- 1GPU-hour
  - Cloud vs on-premise

### 3. Three kinds of work: search, training, serving
- Different workloads
  - Search: queue, shared storage
  - Training: multi-gpus, fast network, saving intermediate progress
  - Serving: 1 dedicated GPU per running, access rules
- Scheduler (Slurm)  

### 4. Cluster, rack, node: three levels of design
- Cluster: neworks, services, who does what
- Rack: location, power, cooling, cables
- Node: 2 CPUs, 512GB RAM, 48GB each, 8 NVME, multiple NIC ports
- BMC: a small chip/computer that manages the server
  - Isolatd network
- The racks 
  - R01: 2U each, PDU-A, PDU-B
  - R02: switch, management, storage  

### 5. A tour of the reference cluster and the simulator
- R01: gpu01,02,03,04
- R02: sw-core01, mgmt01, storage01
  - fw01 (firewall) for outside communication
- Cluster Lab: a free cluster simulator in the browser

### 6. Section 1 recap: why build, and what

### Quiz 1: Section 1 quiz: why build, and the reference cluster

## Section 2: How a server boots: the training bench

### 7. One cable, one network: addresses first
- pxe (a single linux box) - switch - node01 (empty/power off)
  - pxe: 192.168.50.10
  - node01: 192.168.50.101
- subnet: 192.168.50.0/24
- ARP: checking how has a certain IP
- Two kinds of silence
  - Destination host unreachable
  - 100% packet loss: packet sent but none returned

### 8. Lab: give the bench its address
- Step B.1
  - Read the bench kit notes.
  - Look at the interfaces: which one has a link, which one has an address.
  - Work out the subnet with ipcalc: network, broadcast, usable range.
  - Give the bench interface its static address with netplan and check the route.
  - Ping the address planned for node01. It is powered off: see what the neighbour table says.
```bash
pxe (bench): cat bench/README.md
pxe (bench): ip -br link
lo               UNKNOWN        00:00:00:00:00:00 <LOOPBACK,UP,LOWER_UP> 
enp4s0           DOWN           00:e0:4d:e1:15:5d <NO-CARRIER,BROADCAST,MULTICAST,UP> 
wlp3s0           UP             48:9e:9d:e5:f0:53 <BROADCAST,MULTICAST,UP,LOWER_UP> 
pxe (bench): ip -br addr
pxe (bench): ipcalc 192.168.50.10/24
pxe (bench): cat bench/netplan/60-bench.yaml
pxe (bench): sudo install -m 600 bench/netplan/60-bench.yaml /etc/netplan/60-bench.yaml
pxe (bench): sudo netplan apply
pxe (bench): ip -br addr show enp1s0
pxe (bench): ip route
pxe (bench): ping -c 2 192.168.50.101 # must fail as the node is power-off -> 100% packet loss
pxe (bench): ip neigh show dev enp1s0 # will fail
```

### 9. First power-on: a server with nothing to boot
- pxe has its own address
- Now assign addresses to other machines
- node01 has a blank disk and will not boot up
  - PXE boot not work as no offer is made

### 10. Lab: power on a blank server
- Step B.2
- pxe:192.168.50.10
- node01 fails to boot
  - Press the power button on the Boot bench screen and watch: POST, the hot keys, "Start PXE over IPv4", the error.
  - While the server keeps retrying, capture its requests on the wire from the pxe box.
  - Confirm that nothing on the pxe box listens on the DHCP port (67).
  - Optional: unplug the cable and power-cycle. The message changes.
```bash
sre@pxe:~$ sudo tcpdump -ni enp1s0 -c 4 port 67 or port 68
tcpdump: verbose output suppressed, use -v[v]... for full protocol decode
listening on enp1s0, link-type EN10MB (Ethernet), snapshot length 262144 bytes
02:03:02.118204 IP 0.0.0.0.68 > 255.255.255.255.67: BOOTP/DHCP, Request from 02:7b:25:d4:1c:e8, length 347
02:03:06.222933 IP 0.0.0.0.68 > 255.255.255.255.67: BOOTP/DHCP, Request from 02:7b:25:d4:1c:e8, length 347
02:03:10.327662 IP 0.0.0.0.68 > 255.255.255.255.67: BOOTP/DHCP, Request from 02:7b:25:d4:1c:e8, length 347
02:03:14.432391 IP 0.0.0.0.68 > 255.255.255.255.67: BOOTP/DHCP, Request from 02:7b:25:d4:1c:e8, length 347
4 packets captured
4 packets received by filter
0 packets dropped by kernel
sre@pxe:~$ sudo ss -ulnp
State  Recv-Q Send-Q         Local Address:Port      Peer Address:Port Process
UNCONN 0      0                 127.0.0.54:53         0.0.0.0:*    users:(("systemd-resolve",pid=612,fd=16))
UNCONN 0      0              127.0.0.53%lo:53         0.0.0.0:*    users:(("systemd-resolve",pid=612,fd=14))
UNCONN 0      0         172.16.8.57%enp2s0:68         0.0.0.0:*    users:(("systemd-network",pid=588,fd=22))
```
### 11. Answer the server: DHCP, TFTP, a boot loader
- PXE boot step: boot list -> DHCP -> TFTP -> GRUB -> Kernel -> installer
- dnsmasq: DHCP + DNS + TFTP
- 3 power-cycles, three endings
  - DHCP only: PXE-E53, offers only
  - + TFTP: PXE-E23, file not found
  - + boot menu: GRUB, Kernel, no installer
- PXE error message
  - PXE-E16: no answer/no DHCP
  - PXE-E53: no boot file name
  - See server log

### 12. Lab: build the boot chain with dnsmasq
- Step B.3
  - Install dnsmasq. Its first start fails on every Ubuntu machine: read why.
  - Install the DHCP part of the config, check the syntax, restart, see the port open.
  - Power-cycle node01: a different error on the screen (PXE-E53), and now the server log shows offers.
  - Add the boot file name and TFTP. Power-cycle: the address arrives, the file does not.
  - Unpack the Ubuntu netboot files into the TFTP root and install the boot menu.
  - Power-cycle: GRUB menu, kernel log, then the installer image cannot be fetched.
```bash
sre@pxe:~$ sudo apt install -y dnsmasq
Reading package lists... Done
Building dependency tree... Done
Reading state information... Done
The following NEW packages will be installed:
  dnsmasq-base dnsmasq
0 upgraded, 2 newly installed, 0 to remove and 0 not upgraded.
Get:1 http://archive.ubuntu.com/ubuntu noble-updates/main amd64 dnsmasq-base amd64 2.90-2ubuntu0.1
Get:2 http://archive.ubuntu.com/ubuntu noble-updates/main amd64 dnsmasq amd64 2.90-2ubuntu0.1
Selecting previously unselected package dnsmasq-base.
Unpacking dnsmasq-base (2.90-2ubuntu0.1) ...
Selecting previously unselected package dnsmasq.
Unpacking dnsmasq (2.90-2ubuntu0.1) ...
Setting up dnsmasq-base (2.90-2ubuntu0.1) ...
Setting up dnsmasq (2.90-2ubuntu0.1) ...
Created symlink /etc/systemd/system/multi-user.target.wants/dnsmasq.service → /usr/lib/systemd/system/dnsmasq.service.
Job for dnsmasq.service failed because the control process exited with error code.
See "systemctl status dnsmasq.service" and "journalctl -xeu dnsmasq.service" for details.
invoke-rc.d: initscript dnsmasq, action "start" failed.
Processing triggers for man-db (2.12.0-4build2) ...
sre@pxe:~$ systemctl status dnsmasq --no-pager
× dnsmasq.service - dnsmasq - A lightweight DHCP and caching DNS server
     Loaded: loaded (/usr/lib/systemd/system/dnsmasq.service; enabled; preset: enabled)
     Active: failed (Result: exit-code) since Tue 2026-11-10 02:04:12 UTC; 7s ago
    Process: 2199 ExecStart=/usr/share/dnsmasq/systemd-helper exec (code=exited, status=2)
        CPU: 12ms
 
Nov 10 02:04:12 pxe dnsmasq[2199]: failed to create listening socket for port 53: Address already in use
Nov 10 02:04:12 pxe dnsmasq[2199]: FAILED to start up
Nov 10 02:04:12 pxe systemd[1]: dnsmasq.service: Control process exited, code=exited, status=2/INVALIDARGUMENT
Nov 10 02:04:12 pxe systemd[1]: dnsmasq.service: Failed with result 'exit-code'.
Nov 10 02:04:12 pxe systemd[1]: Failed to start dnsmasq.service - dnsmasq - A lightweight DHCP and caching DNS server.
sre@pxe:~$ cat bench/dnsmasq/10-dhcp.conf
# DHCP and DNS for the bench network. dnsmasq reads every *.conf in /etc/dnsmasq.d/.
 
# Serve the bench interface only. Never answer DHCP on the office network (enp2s0).
interface=enp1s0
# systemd-resolved already holds 127.0.0.53:53. bind-interfaces makes dnsmasq bind
# only its own addresses (192.168.50.10 and the loopback 127.0.0.1), not the
# wildcard address, so the two do not collide.
bind-interfaces
 
# Addresses for machines we do not know yet, 12 hour lease.
dhcp-range=192.168.50.150,192.168.50.199,12h
# Known machines: MAC address, name, fixed address. This is the address plan.
dhcp-host=02:7b:25:d4:1c:e8,node01,192.168.50.101
dhcp-host=02:7b:25:d4:1d:44,node02,192.168.50.102
# The bench has no router: send no default gateway.
dhcp-option=option:router
 
# Names. Everything under bench.internal is answered here and never forwarded.
domain=bench.internal
local=/bench.internal/
expand-hosts
host-record=pxe.bench.internal,192.168.50.10
sre@pxe:~$ sudo install -m 644 bench/dnsmasq/10-dhcp.conf /etc/dnsmasq.d/10-dhcp.conf
sre@pxe:~$ dnsmasq --test
dnsmasq: syntax check OK.
sre@pxe:~$ sudo systemctl restart dnsmasq
sre@pxe:~$ sudo ss -ulnp
State  Recv-Q Send-Q         Local Address:Port      Peer Address:Port Process
UNCONN 0      0                 127.0.0.54:53         0.0.0.0:*    users:(("systemd-resolve",pid=612,fd=16))
UNCONN 0      0              127.0.0.53%lo:53         0.0.0.0:*    users:(("systemd-resolve",pid=612,fd=14))
UNCONN 0      0         172.16.8.57%enp2s0:68         0.0.0.0:*    users:(("systemd-network",pid=588,fd=22))
UNCONN 0      0                  127.0.0.1:53         0.0.0.0:*    users:(("dnsmasq",pid=2210,fd=6))
UNCONN 0      0              192.168.50.10:53         0.0.0.0:*    users:(("dnsmasq",pid=2210,fd=8))
UNCONN 0      0             0.0.0.0%enp1s0:67         0.0.0.0:*    users:(("dnsmasq",pid=2210,fd=4))
## First power cycle - check node01
sre@pxe:~$ journalctl -u dnsmasq -n 8 --no-pager
Nov 10 02:05:36 pxe dnsmasq-dhcp[2210]: DHCPDISCOVER(enp1s0) 02:7b:25:d4:1c:e8
Nov 10 02:05:36 pxe dnsmasq-dhcp[2210]: DHCPOFFER(enp1s0) 192.168.50.101 02:7b:25:d4:1c:e8
Nov 10 02:05:40 pxe dnsmasq-dhcp[2210]: DHCPDISCOVER(enp1s0) 02:7b:25:d4:1c:e8
Nov 10 02:05:40 pxe dnsmasq-dhcp[2210]: DHCPOFFER(enp1s0) 192.168.50.101 02:7b:25:d4:1c:e8
Nov 10 02:05:44 pxe dnsmasq-dhcp[2210]: DHCPDISCOVER(enp1s0) 02:7b:25:d4:1c:e8
Nov 10 02:05:44 pxe dnsmasq-dhcp[2210]: DHCPOFFER(enp1s0) 192.168.50.101 02:7b:25:d4:1c:e8
Nov 10 02:05:48 pxe dnsmasq-dhcp[2210]: DHCPDISCOVER(enp1s0) 02:7b:25:d4:1c:e8
Nov 10 02:05:48 pxe dnsmasq-dhcp[2210]: DHCPOFFER(enp1s0) 192.168.50.101 02:7b:25:d4:1c:e8
sre@pxe:~$ cat bench/dnsmasq/20-pxe.conf
# Network boot: DHCP option 67 (boot file name) and the built-in TFTP server.
# A UEFI server asks for an EFI program. bootx64.efi is shim, signed so Secure Boot accepts it.
dhcp-boot=bootx64.efi
enable-tftp
tftp-root=/srv/tftp
sre@pxe:~$ sudo install -m 644 bench/dnsmasq/20-pxe.conf /etc/dnsmasq.d/20-pxe.conf
sre@pxe:~$ sudo mkdir -p /srv/tftp
sre@pxe:~$ sudo systemctl restart dnsmasq
## Second power cycle - check node01
sre@pxe:~$ journalctl -u dnsmasq -n 5 --no-pager
Nov 10 02:06:53 pxe dnsmasq-dhcp[2220]: DHCPDISCOVER(enp1s0) 02:7b:25:d4:1c:e8
Nov 10 02:06:53 pxe dnsmasq-dhcp[2220]: DHCPOFFER(enp1s0) 192.168.50.101 02:7b:25:d4:1c:e8
Nov 10 02:06:54 pxe dnsmasq-dhcp[2220]: DHCPREQUEST(enp1s0) 192.168.50.101 02:7b:25:d4:1c:e8
Nov 10 02:06:54 pxe dnsmasq-dhcp[2220]: DHCPACK(enp1s0) 192.168.50.101 02:7b:25:d4:1c:e8 node01
Nov 10 02:06:55 pxe dnsmasq-tftp[2220]: file /srv/tftp/bootx64.efi not found for 192.168.50.101
sre@pxe:~$ tar -tzf iso/ubuntu-24.04.3-netboot-amd64.tar.gz # from ubuntu network archive
./
./amd64/
./amd64/bootx64.efi
./amd64/grub/
./amd64/grub/grub.cfg
./amd64/grubx64.efi
./amd64/initrd
./amd64/ldlinux.c32
./amd64/linux
./amd64/pxelinux.0
./amd64/pxelinux.cfg/
./amd64/pxelinux.cfg/default
sre@pxe:~$ sudo tar -xzf iso/ubuntu-24.04.3-netboot-amd64.tar.gz -C /srv/tftp --strip-components=2
sre@pxe:~$ ls -l /srv/tftp
total 32
-rw-r--r-- 1 root root     966664 Nov 10 08:41 bootx64.efi
drwxr-xr-x 2 root root       4096 Nov 10 08:41 grub
-rw-r--r-- 1 root root    2320264 Nov 10 08:41 grubx64.efi
-rw-r--r-- 1 root root   74977280 Nov 10 08:41 initrd
-rw-r--r-- 1 root root     119524 Nov 10 08:41 ldlinux.c32
-rw-r--r-- 1 root root   14928264 Nov 10 08:41 linux
-rw-r--r-- 1 root root      42862 Nov 10 08:41 pxelinux.0
drwxr-xr-x 2 root root       4096 Nov 10 08:41 pxelinux.cfg
sre@pxe:~$ cat bench/grub.cfg
# Boot menu for the bench. GRUB fetches this file by TFTP as grub/grub.cfg.
set default=0
set timeout=5
 
menuentry "Install Ubuntu Server 24.04.3 (unattended)" {
    set gfxpayload=keep
    linux  /linux ip=dhcp iso-url=http://192.168.50.10/ubuntu-24.04.3-live-server-amd64.iso autoinstall "ds=nocloud-net;s=http://192.168.50.10/autoinstall/" ---
    initrd /initrd
}
 
menuentry "Boot from local disk" {
    exit 1
}
sre@pxe:~$ sudo install -m 644 bench/grub.cfg /srv/tftp/grub/grub.cfg
# 3rd power cycle - check node01 screen
sre@pxe:~$ journalctl -u dnsmasq -n 14 --no-pager
Nov 10 02:08:18 pxe dnsmasq-dhcp[2220]: DHCPOFFER(enp1s0) 192.168.50.101 02:7b:25:d4:1c:e8
Nov 10 02:08:19 pxe dnsmasq-dhcp[2220]: DHCPREQUEST(enp1s0) 192.168.50.101 02:7b:25:d4:1c:e8
Nov 10 02:08:19 pxe dnsmasq-dhcp[2220]: DHCPACK(enp1s0) 192.168.50.101 02:7b:25:d4:1c:e8 node01
Nov 10 02:08:20 pxe dnsmasq-tftp[2220]: sent /srv/tftp/bootx64.efi to 192.168.50.101
Nov 10 02:08:21 pxe dnsmasq-tftp[2220]: sent /srv/tftp/grubx64.efi to 192.168.50.101
Nov 10 02:08:21 pxe dnsmasq-tftp[2220]: file /srv/tftp/grub/grub.cfg-01-02-7b-25-d4-1c-e8 not found for 192.168.50.101
Nov 10 02:08:21 pxe dnsmasq-tftp[2220]: file /srv/tftp/grub/grub.cfg-C0A83265 not found for 192.168.50.101
Nov 10 02:08:21 pxe dnsmasq-tftp[2220]: sent /srv/tftp/grub/grub.cfg to 192.168.50.101
Nov 10 02:08:27 pxe dnsmasq-tftp[2220]: sent /srv/tftp/linux to 192.168.50.101
Nov 10 02:08:29 pxe dnsmasq-tftp[2220]: sent /srv/tftp/initrd to 192.168.50.101
Nov 10 02:08:40 pxe dnsmasq-dhcp[2220]: DHCPDISCOVER(enp1s0) 02:7b:25:d4:1c:e8
Nov 10 02:08:40 pxe dnsmasq-dhcp[2220]: DHCPOFFER(enp1s0) 192.168.50.101 02:7b:25:d4:1c:e8
Nov 10 02:08:41 pxe dnsmasq-dhcp[2220]: DHCPREQUEST(enp1s0) 192.168.50.101 02:7b:25:d4:1c:e8
Nov 10 02:08:41 pxe dnsmasq-dhcp[2220]: DHCPACK(enp1s0) 192.168.50.101 02:7b:25:d4:1c:e8 node01
```

### 13. Install with no hands, then give it a name
- TFTP is too slow to handle 3GB installer
- HTTP does the work
- Autoinstall: reads hostname, disk key, ...

### 14. Lab: an unattended install, then a name
- Step B.4
  - Install a web server and an APT proxy on the pxe box. Publish the ISO.
  - Power-cycle: the installer starts but waits for a person. Read why.
  - Read the answers file, publish it with its (empty) meta-data, test both URLs.
  - Power-cycle and watch the whole run: install, reboot, GRUB from disk, kernel, systemd, login prompt.
  - Read the web log and the lease. Resolve the name forward and backward, ping it, log in over SSH.
```bash
sre@pxe:~$ sudo apt install -y nginx apt-cacher-ng # installing web server
Reading package lists... Done
Building dependency tree... Done
Reading state information... Done
The following NEW packages will be installed:
  nginx-common nginx apt-cacher-ng
0 upgraded, 3 newly installed, 0 to remove and 0 not upgraded.
Get:1 http://archive.ubuntu.com/ubuntu noble-updates/main amd64 nginx-common all 1.24.0-2ubuntu7.5
Get:2 http://archive.ubuntu.com/ubuntu noble-updates/main amd64 nginx amd64 1.24.0-2ubuntu7.5
Get:3 http://archive.ubuntu.com/ubuntu noble-updates/universe amd64 apt-cacher-ng amd64 3.7.4-1ubuntu5
Selecting previously unselected package nginx-common.
Unpacking nginx-common (1.24.0-2ubuntu7.5) ...
Selecting previously unselected package nginx.
Unpacking nginx (1.24.0-2ubuntu7.5) ...
Selecting previously unselected package apt-cacher-ng.
Unpacking apt-cacher-ng (3.7.4-1ubuntu5) ...
Setting up nginx-common (1.24.0-2ubuntu7.5) ...
Setting up nginx (1.24.0-2ubuntu7.5) ...
Setting up apt-cacher-ng (3.7.4-1ubuntu5) ...
Created symlink /etc/systemd/system/multi-user.target.wants/nginx.service → /usr/lib/systemd/system/nginx.service.
Created symlink /etc/systemd/system/multi-user.target.wants/apt-cacher-ng.service → /usr/lib/systemd/system/apt-cacher-ng.service.
Processing triggers for man-db (2.12.0-4build2) ...
sre@pxe:~$ sudo install -m 644 iso/ubuntu-24.04.3-live-server-amd64.iso /var/www/html/
# first power cycle of node01: no valid seed found
sre@pxe:~$ cat bench/autoinstall/user-data
#cloud-config
# Answers for the Ubuntu Server installer. Fetched over HTTP; the kernel command line says where (ds=nocloud-net).
autoinstall:
  version: 1
  locale: en_US.UTF-8
  keyboard:
    layout: us
  identity:
    hostname: node01
    username: ubuntu
    # SHA-512 hash of the bench console password. Never a real password in a file like this.
    password: "$6$bench$Yk3m0oQe7P1yVtq9w2C8sXJ4nL6uZ0aHhB5dRrT1fGgK7iUu2Ee9\
      MmNn3Ww8SsDd4Aa6Zz1Xx5Cc7Vv0Bb2Qq."
  ssh:
    install-server: true
    allow-pw: false
    authorized-keys:
      - ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIPq8mVn3x0sT2cYd7Lw5RkJf9ZbU1hGe6oNa4tXyQvWm sre@pxe
  storage:
    layout:
      name: direct
  apt:
    fallback: offline-install
  shutdown: reboot
sre@pxe:~$ sudo install -D -m 644 bench/autoinstall/user-data /var/www/html/autoinstall/user-data
sre@pxe:~$ sudo install -D -m 644 bench/autoinstall/meta-data /var/www/html/autoinstall/meta-data
sre@pxe:~$ curl -I http://192.168.50.10/ubuntu-24.04.3-live-server-amd64.iso # testing file
HTTP/1.1 200 OK
Server: nginx/1.24.0 (Ubuntu)
Date: Tue, 10 Nov 2026 02:10:05 GMT
Content-Type: application/octet-stream
Content-Length: 3213064192
Last-Modified: Tue, 10 Nov 2026 01:58:12 GMT
Connection: keep-alive
ETag: "bf837800-6412a7c0"
Accept-Ranges: bytes
 
sre@pxe:~$ curl -s http://192.168.50.10/autoinstall/user-data | head -4
#cloud-config
# Answers for the Ubuntu Server installer. Fetched over HTTP; the kernel command line says where (ds=nocloud-net).
autoinstall:
  version: 1
sre@pxe:~$ sudo tail -n 5 /var/log/nginx/access.log
192.168.50.101 - - [10/Nov/2026:02:10:37 +0000] "GET /autoinstall/meta-data HTTP/1.1" 404 162 "-" "Cloud-Init/24.4.1-0ubuntu0~24.04.3"
192.168.50.101 - - [10/Nov/2026:02:11:18 +0000] "GET /ubuntu-24.04.3-live-server-amd64.iso HTTP/1.1" 200 3213064192 "-" "Wget"
192.168.50.101 - - [10/Nov/2026:02:11:52 +0000] "GET /autoinstall/meta-data HTTP/1.1" 200 0 "-" "Cloud-Init/24.4.1-0ubuntu0~24.04.3"
192.168.50.101 - - [10/Nov/2026:02:11:53 +0000] "GET /autoinstall/user-data HTTP/1.1" 200 739 "-" "Cloud-Init/24.4.1-0ubuntu0~24.04.3"
192.168.50.101 - - [10/Nov/2026:02:11:54 +0000] "GET /autoinstall/vendor-data HTTP/1.1" 404 162 "-" "Cloud-Init/24.4.1-0ubuntu0~24.04.3"
sre@pxe:~$ cat /var/lib/misc/dnsmasq.leases
1794320273 02:7b:25:d4:1c:e8 192.168.50.101 node01 01:02:7b:25:d4:1c:e8
sre@pxe:~$ dig +short node01.bench.internal @192.168.50.10
192.168.50.101
sre@pxe:~$ dig -x 192.168.50.101 @192.168.50.10 +short
node01.bench.internal.
sre@pxe:~$ dig +short node02.bench.internal @192.168.50.10
sre@pxe:~$ resolvectl query node01.bench.internal
node01.bench.internal: 192.168.50.101      -- link: enp1s0
 
-- Information acquired via protocol DNS in 1.2ms.
-- Data is authenticated: no; Data was acquired via local or encrypted transport: no
-- Data from: network
sre@pxe:~$ ping -c 2 node01.bench.internal
PING node01.bench.internal (192.168.50.101) 56(84) bytes of data.
64 bytes from node01.bench.internal (192.168.50.101): icmp_seq=1 ttl=64 time=0.412 ms
64 bytes from node01.bench.internal (192.168.50.101): icmp_seq=2 ttl=64 time=0.371 ms
 
--- node01.bench.internal ping statistics ---
2 packets transmitted, 2 received, 0% packet loss, time 1002ms
rtt min/avg/max/mdev = 0.360/0.385/0.412/0.016 ms
sre@pxe:~$ ssh ubuntu@node01.bench.internal hostname -f
Warning: Permanently added 'node01.bench.internal' (ED25519) to the list of known hosts.
node01.bench.internal
```
- Log in to gpu01.
- Run stress-ng for ten minutes.
- Read the memory error summary and the kernel log.
```bash
ops@mgmt01:~/server-infrastructure$ ssh ubuntu@10.20.0.11
Welcome to Ubuntu 24.04.3 LTS (GNU/Linux 6.8.0-87-generic x86_64)
 
 * Documentation:  https://help.ubuntu.com
 
  System information as of Tue, 10 Nov 2026 08:21:24 UTC
 
  System load:  0.08               Processes:             612
  Usage of /:   0.9% of 879.05GB   Users logged in:       0
  Memory usage: 1%                 IPv4 address for eno1.20: 10.20.0.11
 
Last login: never
ubuntu@gpu01:~$ sudo stress-ng --cpu 64 --vm 8 --vm-bytes 80% --timeout 10m --metrics-brief
stress-ng: info:  [48211] setting to a 10 mins, 0 secs run per stressor
stress-ng: info:  [48211] dispatching hogs: 64 cpu, 8 vm
stress-ng: info:  [48211] skipped: 0
stress-ng: info:  [48211] passed: 72: cpu (64) vm (8)
stress-ng: info:  [48211] failed: 0
stress-ng: metrc: [48211] stressor       bogo ops real time  usr time  sys time   bogo ops/s     bogo ops/s
stress-ng: metrc: [48211]                           (secs)    (secs)    (secs)   (real time) (usr+sys time)
stress-ng: metrc: [48211] cpu            41528376    600.00  38298.41      2.07     69213.96        1084.28
stress-ng: metrc: [48211] vm             89431102    600.02   3611.74   1183.90    149047.54       18648.60
stress-ng: info:  [48211] successful run completed in 10 mins, 0.04 secs
ubuntu@gpu01:~$ sudo ras-mc-ctl --summary
No Memory errors.
 
No PCIe AER errors.
 
No Extlog errors.
 
No MCE errors.
ubuntu@gpu01:~$ sudo dmesg | grep -iE "mce|edac|thermal"
ubuntu@gpu01:~$ exit
logout
Connection to 10.20.0.11 closed.
ops@mgmt01:~/server-infrastructure$ 
```
- List the NVMe drives.
- Check SMART on an OS disk and the NVMe log of a data disk.
- Run a 60-second random-read benchmark.
```bash
ops@mgmt01:~/server-infrastructure$ ssh ubuntu@10.20.0.11
Welcome to Ubuntu 24.04.3 LTS (GNU/Linux 6.8.0-87-generic x86_64)
 
 * Documentation:  https://help.ubuntu.com
 
  System information as of Tue, 10 Nov 2026 08:32:23 UTC
 
  System load:  0.08               Processes:             612
  Usage of /:   0.9% of 879.05GB   Users logged in:       0
  Memory usage: 1%                 IPv4 address for eno1.20: 10.20.0.11
 
Last login: never
ubuntu@gpu01:~$ sudo nvme list
Node                  Generic               SN                   Model                                    Namespace  Usage                      Format           FW Rev
--------------------- --------------------- -------------------- ---------------------------------------- ---------- -------------------------- ---------------- --------
/dev/nvme0n1          /dev/ng0n1            PHAXJ7K001A3P8     RS Enterprise NVMe RI U.2 3.84TB        0x1          3.84  TB /   3.84  TB    512   B +  0 B   1.2.8
/dev/nvme1n1          /dev/ng1n1            PHAXJ7K002A3P8     RS Enterprise NVMe RI U.2 3.84TB        0x1          3.84  TB /   3.84  TB    512   B +  0 B   1.2.8
/dev/nvme2n1          /dev/ng2n1            PHAXJ7K003A3P8     RS Enterprise NVMe RI U.2 3.84TB        0x1          3.84  TB /   3.84  TB    512   B +  0 B   1.2.8
/dev/nvme3n1          /dev/ng3n1            PHAXJ7K004A3P8     RS Enterprise NVMe RI U.2 3.84TB        0x1          3.84  TB /   3.84  TB    512   B +  0 B   1.2.8
/dev/nvme4n1          /dev/ng4n1            PHAXJ7K005A3P8     RS Enterprise NVMe RI U.2 3.84TB        0x1          3.84  TB /   3.84  TB    512   B +  0 B   1.2.8
/dev/nvme5n1          /dev/ng5n1            PHAXJ7K006A3P8     RS Enterprise NVMe RI U.2 3.84TB        0x1          3.84  TB /   3.84  TB    512   B +  0 B   1.2.8
/dev/nvme6n1          /dev/ng6n1            PHAXJ7K007A3P8     RS Enterprise NVMe RI U.2 3.84TB        0x1          3.84  TB /   3.84  TB    512   B +  0 B   1.2.8
/dev/nvme7n1          /dev/ng7n1            PHAXJ7K008A3P8     RS Enterprise NVMe RI U.2 3.84TB        0x1          3.84  TB /   3.84  TB    512   B +  0 B   1.2.8
ubuntu@gpu01:~$ sudo smartctl -H /dev/sda
smartctl 7.4 2023-08-01 r5530 [x86_64-linux-6.8.0-87-generic] (local build)
 
=== START OF READ SMART DATA SECTION ===
SMART overall-health self-assessment test result: PASSED
 
ubuntu@gpu01:~$ sudo nvme smart-log /dev/nvme0n1
Smart Log for NVME device:nvme0n1 namespace-id:ffffffff
critical_warning                        : 0
temperature                             : 34 °C (307 K)
available_spare                         : 100%
available_spare_threshold               : 10%
percentage_used                         : 0%
data_units_read                         : 1,204
data_units_written                      : 318
power_on_hours                          : 41
unsafe_shutdowns                        : 2
media_errors                            : 0
num_err_log_entries                     : 0
ubuntu@gpu01:~$ sudo fio --name=randread --filename=/dev/nvme0n1 --rw=randread --bs=4k --iodepth=64 --numjobs=4 --runtime=60 --time_based --direct=1 --ioengine=libaio --group_reporting --readonly
randread: (g=0): rw=randread, bs=(R) 4096B-4096B, (W) 4096B-4096B, (T) 4096B-4096B, ioengine=libaio, iodepth=64
...
fio-3.36
Starting 4 processes
Jobs: 4 (f=4): [r(4)][100.0%][r=2391MiB/s][r=612k IOPS][eta 00m:00s]
randread: (groupid=0, jobs=4): err= 0: pid=51877
  read: IOPS=612k, BW=2391MiB/s (2508MB/s)(140.1GiB/60001msec)
    slat (nsec): min=1210, max=412008, avg=2988.41, stdev=1422.07
    clat percentiles (usec):
     |  1.00th=[  180],  5.00th=[  235], 50.00th=[   396], 90.00th=[   578],
     | 99.00th=[   816], 99.90th=[  1483], 99.99th=[  3294]
  cpu          : usr=6.91%, sys=24.30%, ctx=9412877, majf=0, minf=312
 
Run status group 0 (all jobs):
   READ: bw=2391MiB/s (2508MB/s), io=140.1GiB, run=60001-60001msec
ubuntu@gpu01:~$ exit
logout
Connection to 10.20.0.11 closed.
ops@mgmt01:~/server-infrastructure$ 
```
- Read temperature, power and ECC counters.
- Run the level 3 DCGM diagnostic.
- Search the kernel log for Xid.
```bash
ops@mgmt01:~/server-infrastructure$ ssh ubuntu@10.20.0.11
Welcome to Ubuntu 24.04.3 LTS (GNU/Linux 6.8.0-87-generic x86_64)
 
 * Documentation:  https://help.ubuntu.com
 
  System information as of Tue, 10 Nov 2026 08:34:15 UTC
 
  System load:  0.08               Processes:             612
  Usage of /:   0.9% of 879.05GB   Users logged in:       0
  Memory usage: 1%                 IPv4 address for eno1.20: 10.20.0.11
 
Last login: never
ubuntu@gpu01:~$ nvidia-smi --query-gpu=index,name,temperature.gpu,power.draw,memory.total,ecc.errors.uncorrected.volatile.total --format=csv
index, name, temperature.gpu, power.draw [W], memory.total [MiB], ecc.errors.uncorrected.volatile.total
0, NVIDIA L40S, 31, 33.40 W, 46068 MiB, 0
1, NVIDIA L40S, 32, 34.40 W, 46068 MiB, 0
2, NVIDIA L40S, 33, 35.40 W, 46068 MiB, 0
3, NVIDIA L40S, 34, 36.40 W, 46068 MiB, 0
ubuntu@gpu01:~$ sudo dcgmi diag -r 3
Successfully ran diagnostic for group.
+---------------------------+------------------------------------------------+
| Diagnostic                | Result                                         |
+===========================+================================================+
|-----  Metadata  ----------+------------------------------------------------|
| DCGM Version              | 4.1.1                                          |
| Driver Version Detected   | 570.195.03                                     |
| GPU Device IDs Detected   | 26b9,26b9,26b9,26b9                            |
|-----  Deployment  --------+------------------------------------------------|
| software                  | Pass                                           |
+-----  Hardware  ----------+------------------------------------------------+
| memory                    | Pass                                           |
| diagnostic                | Pass                                           |
+-----  Integration  -------+------------------------------------------------+
| pcie                      | Pass                                           |
+-----  Stress  ------------+------------------------------------------------+
| targeted_stress           | Pass                                           |
| targeted_power            | Pass                                           |
| memory_bandwidth          | Pass                                           |
+---------------------------+------------------------------------------------+
ubuntu@gpu01:~$ sudo journalctl -k -b | grep -i xid
ubuntu@gpu01:~$ exit
logout
Connection to 10.20.0.11 closed.
ops@mgmt01:~/server-infrastructure$ 
```

### 15. Inside the running system: boot record, names, packages, drivers
- What every fresh server needs
  - Name + resolver: names -> addresses
  - Packages
  - driver <-> device: network card, gpu card, ...
- node01 is not connected into internet
  - pxe must proxy for the package update

### 16. Lab: read the boot record, install a package, find a driver
- Step B.5
  - Log in on the console (tty1) on the Boot bench screen.
  - Read how the system booted: kernel command line, time per stage, firmware boot entries, disks.
  - Find the hardware messages in the kernel log.
  - Check address, route and resolver. There is no default route: that is deliberate.
  - Try apt without a proxy, set the proxy, install chrony, look at the service.
  - Find the driver of the network card and who signed it. Check Secure Boot.
```bash
ubuntu@node01:~$ hostnamectl
 Static hostname: node01
       Icon name: computer-server
         Chassis: server 🖳
      Machine ID: b7c2e9d04a1f4e3c9d8b7a6f5e4d3c2b
         Boot ID: 1d2c3b4a5f6e4d7c8b9a0f1e2d3c4b5a
Operating System: Ubuntu 24.04.3 LTS
          Kernel: Linux 6.8.0-71-generic
    Architecture: x86-64
 Hardware Vendor: Reference Systems
  Hardware Model: RS-1000 G2
Firmware Version: 1.14.1
   Firmware Date: Fri 2025-03-14
    Firmware Age: 1y 7month 3w 6d
ubuntu@node01:~$ cat /proc/cmdline
BOOT_IMAGE=/boot/vmlinuz-6.8.0-71-generic root=UUID=5f1e7a0c-6c1e-4d0a-9b57-3e2b41c7d9aa ro
ubuntu@node01:~$ systemd-analyze # shows how long it took to boot
Startup finished in 11.214s (firmware) + 3.870s (loader) + 4.102s (kernel) + 14.630s (userspace) = 33.817s 
graphical.target reached after 14.582s in userspace.
ubuntu@node01:~$ systemd-analyze blame | head -5
6.412s systemd-networkd-wait-online.service
2.104s cloud-init-local.service
1.871s cloud-init.service
1.204s snapd.seeded.service
 912ms cloud-config.service
ubuntu@node01:~$ sudo efibootmgr
BootCurrent: 0005
Timeout: 0 seconds
BootOrder: 0005,0001
Boot0001* PXE Device 1: Embedded NIC 1 Port 1 Partition 1	VenHw(3a191845-5f86-4e78-8fce-c4cff59f9daa)
Boot0005* ubuntu	HD(1,GPT,2c4e8a1f-7b3d-4f0e-9a6c-1d5b8e2f7c90,0x800,0x219800)/File(\EFI\ubuntu\shimx64.efi)
ubuntu@node01:~$ lsblk
NAME   MAJ:MIN RM   SIZE RO TYPE MOUNTPOINTS
sda      8:0    0 447.1G  0 disk 
├─sda1   8:1    0     1G  0 part /boot/efi
└─sda2   8:2    0 446.1G  0 part /
sdb      8:16   0 447.1G  0 disk 
ubuntu@node01:~$ sudo dmesg | grep -i -E 'secure|tg3|sda'
[    0.000000] secureboot: Secure boot enabled
[    0.000000] Kernel is locked down from EFI Secure Boot mode; see man kernel_lockdown.7
[    2.563054] tg3 0000:04:00.0 eth0: Tigon3 [partno(BCM95720) rev 5720000] (PCI Express) MAC address 02:7b:25:d4:1c:e8
[    2.621174] tg3 0000:04:00.0 eno8303: renamed from eth0
[    2.838792] sd 0:0:0:0: [sda] 937703088 512-byte logical blocks: (480 GB/447 GiB)
[    2.839594] sd 0:0:0:0: [sda] Attached SCSI disk
[    3.060218]  sda: sda1 sda2
[    3.871422] EXT4-fs (sda2): mounted filesystem 5f1e7a0c-6c1e-4d0a-9b57-3e2b41c7d9aa ro with ordered data mode. Quota mode: none.
[    6.708256] tg3 0000:04:00.0 eno8303: Link is up at 1000 Mbps, full duplex
ubuntu@node01:~$ journalctl -b --no-pager | tail -4
Nov 10 02:17:36 node01 sshd[1104]: Server listening on 0.0.0.0 port 22.
Nov 10 02:17:36 node01 systemd[1]: Started ssh.service - OpenBSD Secure Shell server.
Nov 10 02:17:37 node01 systemd[1]: Reached target multi-user.target - Multi-User System.
Nov 10 02:17:37 node01 systemd[1]: Startup finished in 4.102s (kernel) + 14.630s (userspace) = 18.732s.
ubuntu@node01:~$ ip -br addr
lo               UNKNOWN        127.0.0.1/8 ::1/128 
eno8303          UP             192.168.50.101/24 metric 100 fe80::b27b:25ff:fed4:1ce8/64 
eno8403          DOWN           
ubuntu@node01:~$ ip route # cannot reach internet
192.168.50.0/24 dev eno8303 proto kernel scope link src 192.168.50.101 metric 100
192.168.50.10 dev eno8303 proto dhcp scope link src 192.168.50.101 metric 100
ubuntu@node01:~$ resolvectl status
Global
         Protocols: -LLMNR -mDNS -DNSOverTLS DNSSEC=no/unsupported
  resolv.conf mode: stub
 
Link 2 (eno8303)
    Current Scopes: DNS
         Protocols: +DefaultRoute -LLMNR -mDNS -DNSOverTLS DNSSEC=no/unsupported
Current DNS Server: 192.168.50.10
       DNS Servers: 192.168.50.10
        DNS Domain: bench.internal
 
Link 3 (eno8403)
    Current Scopes: none
         Protocols: -DefaultRoute -LLMNR -mDNS -DNSOverTLS DNSSEC=no/unsupported
ubuntu@node01:~$ getent hosts pxe
192.168.50.10   pxe.bench.internal
ubuntu@node01:~$ sudo apt update # not working as internet connection is not made
Ign:1 http://archive.ubuntu.com/ubuntu noble InRelease
Ign:2 http://archive.ubuntu.com/ubuntu noble-updates InRelease
Ign:3 http://archive.ubuntu.com/ubuntu noble-backports InRelease
Ign:4 http://security.ubuntu.com/ubuntu noble-security InRelease
Err:1 http://archive.ubuntu.com/ubuntu noble InRelease
  Cannot initiate the connection to archive.ubuntu.com:80 (185.125.190.82). - connect (101: Network is unreachable)
Err:2 http://archive.ubuntu.com/ubuntu noble-updates InRelease
  Cannot initiate the connection to archive.ubuntu.com:80 (185.125.190.82). - connect (101: Network is unreachable)
Err:3 http://archive.ubuntu.com/ubuntu noble-backports InRelease
  Cannot initiate the connection to archive.ubuntu.com:80 (185.125.190.82). - connect (101: Network is unreachable)
Err:4 http://security.ubuntu.com/ubuntu noble-security InRelease
  Cannot initiate the connection to security.ubuntu.com:80 (185.125.190.82). - connect (101: Network is unreachable)
Reading package lists... Done
Building dependency tree... Done
Reading state information... Done
All packages are up to date.
W: Failed to fetch http://archive.ubuntu.com/ubuntu/dists/noble/InRelease  Cannot initiate the connection to archive.ubuntu.com:80 (185.125.190.82). - connect (101: Network is unreachable)
W: Failed to fetch http://archive.ubuntu.com/ubuntu/dists/noble-updates/InRelease  Cannot initiate the connection to archive.ubuntu.com:80 (185.125.190.82). - connect (101: Network is unreachable)
W: Failed to fetch http://archive.ubuntu.com/ubuntu/dists/noble-backports/InRelease  Cannot initiate the connection to archive.ubuntu.com:80 (185.125.190.82). - connect (101: Network is unreachable)
W: Failed to fetch http://security.ubuntu.com/ubuntu/dists/noble-security/InRelease  Cannot initiate the connection to security.ubuntu.com:80 (185.125.190.82). - connect (101: Network is unreachable)
W: Some index files failed to download. They have been ignored, or old ones used instead.
ubuntu@node01:~$ echo 'Acquire::http::Proxy "http://192.168.50.10:3142";' | sudo tee /etc/apt/apt.conf.d/01proxy
Acquire::http::Proxy "http://192.168.50.10:3142";
ubuntu@node01:~$ sudo apt update # now works as proxy is enabled
Get:1 http://security.ubuntu.com/ubuntu noble-security InRelease [126 kB]
Hit:2 http://archive.ubuntu.com/ubuntu noble InRelease
Get:3 http://archive.ubuntu.com/ubuntu noble-updates InRelease [126 kB]
Get:4 http://archive.ubuntu.com/ubuntu noble-backports InRelease [126 kB]
Get:5 http://archive.ubuntu.com/ubuntu noble-updates/main amd64 Packages [1,512 kB]
Get:6 http://archive.ubuntu.com/ubuntu noble-updates/universe amd64 Packages [1,498 kB]
Get:7 http://security.ubuntu.com/ubuntu noble-security/main amd64 Packages [1,238 kB]
Fetched 4,626 kB in 2s (2,313 kB/s)
Reading package lists... Done
Building dependency tree... Done
Reading state information... Done
87 packages can be upgraded. Run 'apt list --upgradable' to see them.
ubuntu@node01:~$ sudo apt install -y chrony
Reading package lists... Done
Building dependency tree... Done
Reading state information... Done
The following packages will be REMOVED:
  systemd-timesyncd
The following NEW packages will be installed:
  chrony
0 upgraded, 1 newly installed, 1 to remove and 87 not upgraded.
Need to get 316 kB of archives.
After this operation, 361 kB of additional disk space will be used.
Get:1 http://archive.ubuntu.com/ubuntu noble-updates/main amd64 chrony amd64 4.5-1ubuntu4.2 [316 kB]
Fetched 316 kB in 0s (2,108 kB/s)
(Reading database ... 83541 files and directories currently installed.)
Removing systemd-timesyncd (255.4-1ubuntu8.10) ...
Selecting previously unselected package chrony.
(Reading database ... 83527 files and directories currently installed.)
Preparing to unpack .../chrony_4.5-1ubuntu4.2_amd64.deb ...
Unpacking chrony (4.5-1ubuntu4.2) ...
Setting up chrony (4.5-1ubuntu4.2) ...
 
Creating config file /etc/chrony/chrony.conf with new version
 
Creating config file /etc/chrony/chrony.keys with new version
Created symlink /etc/systemd/system/chronyd.service → /usr/lib/systemd/system/chrony.service.
Created symlink /etc/systemd/system/multi-user.target.wants/chrony.service → /usr/lib/systemd/system/chrony.service.
Processing triggers for man-db (2.12.0-4build2) ...
ubuntu@node01:~$ systemctl status chrony --no-pager
● chrony.service - chrony, an NTP client/server
     Loaded: loaded (/usr/lib/systemd/system/chrony.service; enabled; preset: enabled)
     Active: active (running) since Tue 2026-11-10 02:21:22 UTC; 15s ago
       Docs: man:chronyd(8)
             man:chronyc(1)
             man:chrony.conf(5)
   Main PID: 2291 (chronyd)
      Tasks: 1 (limit: 76911)
     Memory: 1.4M (peak: 2.6M)
        CPU: 38ms
     CGroup: /system.slice/chrony.service
             └─2291 /usr/sbin/chronyd -F 1
 
Nov 10 02:21:22 node01 chronyd[2291]: chronyd version 4.5 starting (+CMDMON +NTP +REFCLOCK +RTC +PRIVDROP +SCFILTER +SIGND +ASYNCDNS +NTS +SECHASH +IPV6 -DEBUG)
Nov 10 02:21:22 node01 chronyd[2291]: Loaded seccomp filter (level 1)
Nov 10 02:21:22 node01 systemd[1]: Started chrony.service - chrony, an NTP client/server.
ubuntu@node01:~$ dpkg -l chrony
Desired=Unknown/Install/Remove/Purge/Hold
| Status=Not/Inst/Conf-files/Unpacked/halF-conf/Half-inst/trig-aWait/Trig-pend
|/ Err?=(none)/Reinst-required (Status,Err: uppercase=bad)
||/ Name           Version         Architecture Description
+++-==============-===============-============-=====================================================
ii  chrony         4.5-1ubuntu4.2  amd64        Versatile implementation of the Network Time Protocol
ubuntu@node01:~$ lspci -nnk -s 04:00.0
04:00.0 Ethernet controller [0200]: Broadcom Inc. and subsidiaries NetXtreme BCM5720 Gigabit Ethernet PCIe [14e4:165f]
	DeviceName: Embedded NIC 1
	Subsystem: Reference Systems NetXtreme BCM5720 Gigabit Ethernet PCIe [1ff0:0a6b]
	Kernel driver in use: tg3
	Kernel modules: tg3
ubuntu@node01:~$ modinfo tg3 | grep -E 'filename|description|signer|intree'
filename:       /lib/modules/6.8.0-71-generic/kernel/drivers/net/ethernet/broadcom/tg3.ko.zst
description:    Broadcom Tigon3 ethernet driver
intree:         Y
signer:         Build time autogenerated kernel key
ubuntu@node01:~$ sudo ethtool -i eno8303
driver: tg3
version: 6.8.0-71-generic
firmware-version: FFV22.71.3 bc 5720-v1.39
expansion-rom-version: 
bus-info: 0000:04:00.0
supports-statistics: yes
supports-test: yes
supports-eeprom-access: yes
supports-register-dump: yes
supports-priv-flags: no
ubuntu@node01:~$ mokutil --sb-state
SecureBoot enabled
```

### 17. Follow one packet: route, ARP, frame, TCP, DNS
- Name not known: DNS
- Cannot reach: route, ARP
- Connection refused: TCP
- One ping is four packets
  - ARP request
  - ARP reply
  - echo request
  - echo reply


### 18. Lab: watch the packets of one ping, one connection, one name
- Step B.6
  - Read the helper script, then ask the routing table where two targets would be sent.
  - Empty the neighbour table and capture one ping: the ARP question, its answer, then the echo and its reply.
  - Capture a TCP connection to an open port (three-way handshake) and to a closed one (reset). Read the example of a timeout from another network.
  - Capture one DNS question and its answer.
  - Check with ipcalc why a /26 mask would put node01 outside the subnet.
```bash
$ cat bench/trace.sh
#!/bin/bash
# trace.sh FILTER -- COMMAND...
# Capture on the bench interface while one command runs, so you see the packets that command caused.
#   -n  do not turn addresses into names (a name lookup would add packets of its own)
#   -e  print the Ethernet header (source and destination MAC), for ARP only: there the MAC is the point
# IFACE=lo ./trace.sh ... captures on the loopback interface instead.
set -u
filter=$1; shift 2
opts=-ni; case $filter in *arp*) opts=-eni ;; esac
sudo tcpdump $opts "${IFACE:-enp1s0}" -c "${COUNT:-12}" "$filter" 2>/dev/null &
sleep 1
"$@"
sleep 1
sudo pkill -INT tcpdump
wait
sre@pxe:~$ ip route get 192.168.50.101
192.168.50.101 dev enp1s0 src 192.168.50.10 uid 1000 
    cache 
sre@pxe:~$ ip route get 8.8.8.8
8.8.8.8 via 172.16.8.1 dev enp2s0 src 172.16.8.57 uid 1000 
    cache 
sre@pxe:~$ sudo ip neigh flush dev enp1s0 # empty neighbor tables
sre@pxe:~$ ip neigh show dev enp1s0
sre@pxe:~$ bench/trace.sh 'arp or icmp' -- ping -c 1 192.168.50.101
PING 192.168.50.101 (192.168.50.101) 56(84) bytes of data.
64 bytes from 192.168.50.101: icmp_seq=1 ttl=64 time=0.412 ms
 
--- 192.168.50.101 ping statistics ---
1 packets transmitted, 1 received, 0% packet loss, time 1ms
rtt min/avg/max/mdev = 0.360/0.385/0.412/0.016 ms
02:22:55.402250 58:47:ca:71:2e:10 > ff:ff:ff:ff:ff:ff, ethertype ARP (0x0806), length 42: Request who-has 192.168.50.101 tell 192.168.50.10, length 28
02:22:55.402440 02:7b:25:d4:1c:e8 > 58:47:ca:71:2e:10, ethertype ARP (0x0806), length 60: Reply 192.168.50.101 is-at 02:7b:25:d4:1c:e8, length 46
02:22:55.402683 58:47:ca:71:2e:10 > 02:7b:25:d4:1c:e8, ethertype IPv4 (0x0800), length 98: 192.168.50.10 > 192.168.50.101: ICMP echo request, id 7, seq 1, length 64
02:22:55.402979 02:7b:25:d4:1c:e8 > 58:47:ca:71:2e:10, ethertype IPv4 (0x0800), length 98: 192.168.50.101 > 192.168.50.10: ICMP echo reply, id 7, seq 1, length 64
4 packets captured
4 packets received by filter
0 packets dropped by kernel
sre@pxe:~$ ip neigh show dev enp1s0
192.168.50.101 lladdr 02:7b:25:d4:1c:e8 REACHABLE
sre@pxe:~$ bench/trace.sh 'tcp port 22' -- nc -zv 192.168.50.101 22
Connection to 192.168.50.101 22 port [tcp/ssh] succeeded!
02:23:09.402250 192.168.50.10.51230 > 192.168.50.101.22: Flags [S], seq 2841731501, win 64240, options [mss 1460,sackOK,TS val 1184432 ecr 0,nop,wscale 7], length 0
02:23:09.402440 192.168.50.101.22 > 192.168.50.10.51230: Flags [S.], seq 1205516552, ack 2841731502, win 65160, options [mss 1460,sackOK,TS val 903501 ecr 1184432,nop,wscale 7], length 0
02:23:09.402683 192.168.50.10.51230 > 192.168.50.101.22: Flags [.], ack 1, win 502, options [nop,nop,TS val 1184432 ecr 903501], length 0
02:23:09.402979 192.168.50.10.51230 > 192.168.50.101.22: Flags [F.], seq 1, ack 1, win 502, options [nop,nop,TS val 1184433 ecr 903501], length 0
02:23:09.403117 192.168.50.101.22 > 192.168.50.10.51230: Flags [P.], seq 1:42, ack 2, win 510, options [nop,nop,TS val 903508 ecr 1184433], length 41: SSH: SSH-2.0-OpenSSH_9.6p1 Ubuntu-3ubuntu13.13
02:23:09.403308 192.168.50.10.51230 > 192.168.50.101.22: Flags [R], seq 2841731503, win 0, length 0
6 packets captured
6 packets received by filter
0 packets dropped by kernel
sre@pxe:~$ bench/trace.sh 'tcp port 8080' -- nc -zv 192.168.50.101 8080
nc: connect to 192.168.50.101 port 8080 (tcp) failed: Connection refused
02:23:16.402250 192.168.50.10.51279 > 192.168.50.101.8080: Flags [S], seq 2841731508, win 64240, options [mss 1460,sackOK,TS val 1184439 ecr 0,nop,wscale 7], length 0
02:23:16.402440 192.168.50.101.8080 > 192.168.50.10.51279: Flags [R.], seq 0, ack 2841731509, win 0, length 0
2 packets captured
2 packets received by filter
0 packets dropped by kernel
# ✓ PASS (negative test): refused as required. nothing listens on port 8080, so node01 answers the SYN with a reset (RST) and nc reports "Connection refused".
sre@pxe:~$ cat bench/examples/syn-timeout.txt
# EXAMPLE, not captured on this bench: a TCP connection that times out.
# Another network, where a firewall drops packets to port 22 and sends nothing back.
# Nothing on the bench drops packets silently, so the bench cannot show this itself.
# The addresses are from 192.0.2.0/24, a range kept for examples.
#   sudo tcpdump -ni eth0 'tcp port 22' &   nc -zv -w 20 192.0.2.15 22
10:41:02.118204 IP 192.0.2.10.41822 > 192.0.2.15.22: Flags [S], seq 3049185522, win 64240, options [mss 1460,sackOK,TS val 1771204 ecr 0,nop,wscale 7], length 0
10:41:03.140377 IP 192.0.2.10.41822 > 192.0.2.15.22: Flags [S], seq 3049185522, win 64240, options [mss 1460,sackOK,TS val 1772226 ecr 0,nop,wscale 7], length 0
10:41:05.188301 IP 192.0.2.10.41822 > 192.0.2.15.22: Flags [S], seq 3049185522, win 64240, options [mss 1460,sackOK,TS val 1774274 ecr 0,nop,wscale 7], length 0
10:41:09.220544 IP 192.0.2.10.41822 > 192.0.2.15.22: Flags [S], seq 3049185522, win 64240, options [mss 1460,sackOK,TS val 1778306 ecr 0,nop,wscale 7], length 0
10:41:17.412106 IP 192.0.2.10.41822 > 192.0.2.15.22: Flags [S], seq 3049185522, win 64240, options [mss 1460,sackOK,TS val 1786498 ecr 0,nop,wscale 7], length 0
nc: connect to 192.0.2.15 port 22 (tcp) timed out: Operation now in progress
# The same [S] again after 1, 2, 4 and 8 seconds, and never a reply.
# Refused is one [S] answered by [R.]. A timeout is [S], repeated, and no reply.
sre@pxe:~$ IFACE=lo bench/trace.sh 'udp port 53' -- dig +short node01.bench.internal @192.168.50.10
192.168.50.101
02:23:30.402250 192.168.50.10.51377 > 192.168.50.10.53: 23679+ [1au] A? node01.bench.internal. (62)
02:23:30.402440 192.168.50.10.53 > 192.168.50.10.51377: 23679* 1/0/1 A 192.168.50.101 (78)
2 packets captured
2 packets received by filter
0 packets dropped by kernel
sre@pxe:~$ ipcalc 192.168.50.10/26 # if mask /26 is used, 192.168.50.101 becomes unreachable
Address:   192.168.50.10        11000000.10101000.00110010.00 001010
Netmask:   255.255.255.192 = 26 11111111.11111111.11111111.11 000000
Wildcard:  0.0.0.63             00000000.00000000.00000000.00 111111
=>
Network:   192.168.50.0/26      11000000.10101000.00110010.00 000000
HostMin:   192.168.50.1         11000000.10101000.00110010.00 000001
HostMax:   192.168.50.62        11000000.10101000.00110010.00 111110
Broadcast: 192.168.50.63        11000000.10101000.00110010.00 111111
Hosts/Net: 62                    Class C, Private Internet
```

### 19. Section 2 recap: from the power button to a login prompt
- Each message names the missing piece
  - No media present -> cable
  - PXE-E16 -> DHCP answer
  - PXE-E53 -> boot file name
  - PXE-E23 -> boot file
  - (initramfs) -> web server
  - Language menu waits -> answers file (user-data/meta-data)

### Quiz 2: Section 2 quiz: how a server boots

## Section 3: Design: addresses, rack, power and heat

### 20. Network zones: one VLAN per job
- Six zones
  - VLAN 10: BMCs
  - VLAN 20: SSH
  - VLAN 30: researchers - scheduler
  - VLAN 40: install - no passwds. only mgmnt01
  - VLAN 50: storage
  - VLAN 60: GPU to GPU - large packets. no loss
- In address, 10.VLAN.0.XX
  - 10.20.0.11 is VLAN 20
  - 10.50.0.11 is gpu01.11 of VLAN 50  
- Still 10.30.0.1 can reach 10.10.0.1 through a router
  - ACL is required for isolation  

### 21. Lab: read the address plan
- Step 0.1
  - Read the VLAN table on the Design screen.
  - Open the approved design files on the admin laptop.
```bash
sre@sre-laptop:~$ cd ~/cluster-design
sre@sre-laptop:~/cluster-design$ ls -l
total 20
-rw-r--r-- 1 sre sre   438 Nov 10 08:41 README.md
-rw-r--r-- 1 sre sre   968 Nov 10 08:41 assets.csv
drwxr-xr-x 2 sre sre  4096 Nov 10 08:41 bin
-rw-r--r-- 1 sre sre   472 Nov 10 08:41 firewall-matrix.csv
-rw-r--r-- 1 sre sre   393 Nov 10 08:41 ipam.csv
sre@sre-laptop:~/cluster-design$ column -t -s , ipam.csv
vlan  name           subnet        gateway    purpose
10    BMC_OOB        10.10.0.0/24  10.10.0.1  BMC / Redfish
20    OS_MANAGEMENT  10.20.0.0/24  10.20.0.1  OS management / SSH / Ansible
30    DATA_NETWORK   10.30.0.0/24  10.30.0.1  Data and application traffic
40    PROVISIONING   10.40.0.0/24  10.40.0.1  PXE provisioning / DHCP
50    STORAGE        10.50.0.0/24  10.50.0.1  Storage backend
60    GPU_FABRIC     10.60.0.0/24  10.60.0.1  GPU interconnect (RoCE)
```

### 22. The asset inventory: what you own and where it sits
- One row per machine
- Must be written before HW is delivered
- One row holds: service tag, MAC address
- assets.csv
  - Rack position
  - MAC proves cable
  - VLAN per port
  - BMC address
  - install-port MAC

### 23. Lab: find gpu01 in the inventory
- Step 0.2:
  - Open the asset table and find the row for gpu01.
```bash
sre@sre-laptop:~/cluster-design$ column -t -s , ~/cluster-design/assets.csv
server     rack     service_tag  role               bmc_ip      os_ip       bmc_mac            pxe_mac            data_mac           sw_bmc   sw_pxe   sw_data  storage_ip
gpu01      R01-U10  J7K2QX3      GPU Compute        10.10.0.11  10.20.0.11  d0:94:66:a1:10:01  b4:96:91:c2:01:a0  b8:ce:f6:5d:01:10  Eth1/1   Eth1/2   Eth1/3   10.50.0.11
gpu02      R01-U12  J7K2QX4      GPU Compute        10.10.0.12  10.20.0.12  d0:94:66:a1:10:02  b4:96:91:c2:02:a0  b8:ce:f6:5d:02:10  Eth1/4   Eth1/5   Eth1/6   10.50.0.12
gpu03      R01-U14  J7K3RB1      GPU Compute        10.10.0.13  10.20.0.13  d0:94:66:a1:10:03  b4:96:91:c2:03:a0  b8:ce:f6:5d:03:10  Eth1/7   Eth1/8   Eth1/9   10.50.0.13
gpu04      R01-U16  J7K3RB2      GPU Compute        10.10.0.14  10.20.0.14  d0:94:66:a1:10:04  b4:96:91:c2:04:a0  b8:ce:f6:5d:04:10  Eth1/10  Eth1/11  Eth1/12  10.50.0.14
storage01  R02-U04  F4M9TZ2      Storage            10.10.0.31  10.20.0.31  d0:94:66:a1:10:05  b4:96:91:c2:05:a0  b8:ce:f6:5d:05:10  Eth1/13  Eth1/14  Eth1/15  10.50.0.31
mgmt01     R02-U06  F4M9TZ7      MAAS / Management  10.10.0.41  10.20.0.41  d0:94:66:a1:10:06  b4:96:91:c2:06:a0  b8:ce:f6:5d:06:10  Eth1/16  Eth1/17  Eth1/18  10.50.0.41
sre@sre-laptop:~/cluster-design$ grep gpu01 ~/cluster-design/assets.csv
gpu01,R01-U10,J7K2QX3,GPU Compute,10.10.0.11,10.20.0.11,d0:94:66:a1:10:01,b4:96:91:c2:01:a0,b8:ce:f6:5d:01:10,Eth1/1,Eth1/2,Eth1/3,10.50.0.11
sre@sre-laptop:~/cluster-design$ cat ~/cluster-design/firewall-matrix.csv
source,destination,port_protocol,decision
Bastion / admin laptop (10.10.0.100),BMC 10.10.0.0/24,TCP 443,allow
MAAS controller,BMC 10.10.0.0/24,TCP 443,allow
Ansible controller,OS mgmt 10.20.0.0/24,TCP 22,allow
PXE nodes,MAAS rack controller,DHCP / TFTP / HTTP,allow
Compute,Internal DNS/NTP,UDP/TCP 53 / UDP 123,allow
Researcher 10.30.0.0/24,BMC 10.10.0.0/24,any,deny
Researcher 10.30.0.0/24,OS SSH direct,any,deny
Compute,Internet,any,deny
any VLAN,any VLAN,default,deny
```

### 24. Rack power and heat: the arithmetic
- Throttling: GPU becomes hot, and it slows down itself

### 25. Storage and the fast network: what to plan now
- Scratch
  - Wiped out at job end
  - Data that can be made again
- Shared storage
  - Data set & results
  - Over the network
- RAID is NOT backup

### 26. Section 3 recap: the plan before the hardware
- What the design folder holds
  - ipam.csv: networks
  - assets.csv: machines, writing
  - firewall-matrix.csv: allowed flows
    - Everything else must be DENIED
- Keep these 4:
  - One VLAN per job
  - VLAN is Not a firewall
  - MAC proves cable
  - Two different power feeds per machine

### Quiz 3: Section 3 quiz: design before hardware

## Section 4: Cabling, the switch and the BMC

### 27. Rack, power and cable the first server
- Before it goes in
  - change ticket
  - assets.csv
  - wrist strap
  - Service tag
- In GPU nodes
  - BMC to switch: copper cable
  - NIC1/2 to switch: optical cables

### 28. Lab: rack, power and cable gpu01
- Step 1.1
  - Take a power cord from the tray, click PSU 1, then an outlet on PDU-A. Repeat for PSU 2 on PDU-B.
  - Take the copper cable with the SFP module: BMC port to switch port 1 (Eth1/1).
  - Take the 25G fibre set twice: NIC1 to Eth1/2, NIC2 to Eth1/3 (the ports listed in assets.csv).
  - Note the Service Tag and the initial BMC password printed on the label.
  - To practise the physical work itself, open Machine room 3D → Hands-on: install gpu01. It walks through all twelve steps and applies them here.

<img src="./part28.png" height="200">

### 29. VLANs on the switch, and checking the cable against the port
- assets.csv
  - The port map
    - Eth1/1: GPU01 for VLAN10 BMC
    - Eth1/2: GPU01 for VLAN40 install
    - Eth1/3: GPU01 for VLAN30 data
    - ...
    - Eth1/40: research workstation
    - Eth1/47: admin laptop (VLAN10 BMC)
  - Three proofs
    - live link: show interface status
    - MAC per port: show mac address-table
    - name and port: show lldp neighbors

### 30. Lab: VLANs on the switch, then prove the cable
- Step 1.2 and 1.3
  - Enter configuration mode and create five VLANs: 10, 20, 30, 40 and 50.
  - Assign the three gpu01 ports, the laptop port and the researcher port.
  - Enable LLDP so the switch can identify what is on the far end.
```bash
# Configure on switch
sw-core01# configure terminal
Enter configuration commands, one per line. End with CNTL/Z.
sw-core01(config)# vlan 10
sw-core01(config-vlan)# name BMC_OOB
sw-core01(config-vlan)# vlan 20
sw-core01(config-vlan)# name OS_MANAGEMENT
sw-core01(config-vlan)# vlan 30
sw-core01(config-vlan)# name DATA_NETWORK
sw-core01(config-vlan)# vlan 40
sw-core01(config-vlan)# name PROVISIONING
sw-core01(config-vlan)# vlan 50
sw-core01(config-vlan)# name STORAGE
sw-core01(config-vlan)# name STORAGE
sw-core01(config-vlan)# interface Ethernet1/1
sw-core01(config-if)# interface Ethernet1/1
sw-core01(config-if)# interface Ethernet1/1
sw-core01(config-if)# description gpu01-bmc
sw-core01(config-if)# switchport mode access
sw-core01(config-if)# switchport access vlan 10
sw-core01(config-if)# interface Ethernet1/2
sw-core01(config-if)# description gpu01-pxe
sw-core01(config-if)# description gpu01-pxe
sw-core01(config-if)# switchport mode access
sw-core01(config-if)# switchport mode access
sw-core01(config-if)# switchport access vlan 40
sw-core01(config-if)# interface Ethernet1/3
sw-core01(config-if)# description gpu01-data
sw-core01(config-if)# switchport mode access
sw-core01(config-if)# switchport mode access
sw-core01(config-if)# switchport access vlan 30
sw-core01(config-if)# switchport access vlan 30
sw-core01(config-if)# switchport access vlan 30
sw-core01(config-if)# interface Ethernet1/47
sw-core01(config-if)# interface Ethernet1/47
sw-core01(config-if)# interface Ethernet1/47
sw-core01(config-if)# description sre-laptop
sw-core01(config-if)# description sre-laptop
sw-core01(config-if)# switchport mode access
sw-core01(config-if)# switchport mode access
sw-core01(config-if)# switchport access vlan 10
sw-core01(config-if)# interface Ethernet1/40
sw-core01(config-if)# description ws-research01
sw-core01(config-if)# description ws-research01
sw-core01(config-if)# switchport mode access
sw-core01(config-if)# switchport access vlan 30
sw-core01(config-if)# feature lldp
sw-core01(config-if)# end
sw-core01# 
```
- Look at VLANs and port status.
- Find the gpu01 BMC MAC (d094.66a1.1001) in the MAC table: it must be on Eth1/1 in VLAN 10.
```bash
sw-core01# show vlan brief
 
VLAN Name                             Status    Ports
---- -------------------------------- --------- -------------------------------
1    default                          active    Eth1/4, Eth1/5, Eth1/6, Eth1/7
                                                Eth1/8, Eth1/9, Eth1/10, Eth1/11
                                                Eth1/12, Eth1/13, Eth1/14, Eth1/15
                                                Eth1/16, Eth1/17, Eth1/18, Eth1/19
                                                Eth1/20, Eth1/21, Eth1/22, Eth1/23
                                                Eth1/24, Eth1/25, Eth1/26, Eth1/27
                                                Eth1/28, Eth1/29, Eth1/30, Eth1/31
                                                Eth1/32, Eth1/33, Eth1/34, Eth1/35
                                                Eth1/36, Eth1/37, Eth1/38, Eth1/39
                                                Eth1/41, Eth1/42, Eth1/43, Eth1/44
                                                Eth1/45, Eth1/46
10   BMC_OOB                          active    Eth1/1, Eth1/47
20   OS_MANAGEMENT                    active
30   DATA_NETWORK                     active    Eth1/3, Eth1/40
40   PROVISIONING                     active    Eth1/2
50   STORAGE                          active
 
sw-core01# show interface status
 
--------------------------------------------------------------------------------
Port          Name               Status    Vlan      Duplex  Speed   Type
--------------------------------------------------------------------------------
Eth1/1        gpu01-bmc          connected 10        full    1000    1000base-T
Eth1/2        gpu01-pxe          notconnec 40        auto    auto    25Gbase-SR
Eth1/3        gpu01-data         notconnec 30        auto    auto    25Gbase-SR
Eth1/4        --                 xcvrAbsen 1         auto    auto    --
Eth1/5        --                 xcvrAbsen 1         auto    auto    --
Eth1/6        --                 xcvrAbsen 1         auto    auto    --
Eth1/7        --                 xcvrAbsen 1         auto    auto    --
Eth1/8        --                 xcvrAbsen 1         auto    auto    --
Eth1/9        --                 xcvrAbsen 1         auto    auto    --
Eth1/10       --                 xcvrAbsen 1         auto    auto    --
Eth1/11       --                 xcvrAbsen 1         auto    auto    --
Eth1/12       --                 xcvrAbsen 1         auto    auto    --
Eth1/13       --                 xcvrAbsen 1         auto    auto    --
Eth1/14       --                 xcvrAbsen 1         auto    auto    --
Eth1/15       --                 xcvrAbsen 1         auto    auto    --
Eth1/16       --                 xcvrAbsen 1         auto    auto    --
Eth1/17       --                 xcvrAbsen 1         auto    auto    --
Eth1/18       --                 xcvrAbsen 1         auto    auto    --
Eth1/19       --                 xcvrAbsen 1         auto    auto    --
Eth1/20       --                 xcvrAbsen 1         auto    auto    --
Eth1/21       --                 xcvrAbsen 1         auto    auto    --
Eth1/22       --                 xcvrAbsen 1         auto    auto    --
Eth1/23       --                 xcvrAbsen 1         auto    auto    --
Eth1/24       --                 xcvrAbsen 1         auto    auto    --
Eth1/25       --                 xcvrAbsen 1         auto    auto    --
Eth1/26       --                 xcvrAbsen 1         auto    auto    --
Eth1/27       --                 xcvrAbsen 1         auto    auto    --
Eth1/28       --                 xcvrAbsen 1         auto    auto    --
Eth1/29       --                 xcvrAbsen 1         auto    auto    --
Eth1/30       --                 xcvrAbsen 1         auto    auto    --
Eth1/31       --                 xcvrAbsen 1         auto    auto    --
Eth1/32       --                 xcvrAbsen 1         auto    auto    --
Eth1/33       --                 xcvrAbsen 1         auto    auto    --
Eth1/34       --                 xcvrAbsen 1         auto    auto    --
Eth1/35       --                 xcvrAbsen 1         auto    auto    --
Eth1/36       --                 xcvrAbsen 1         auto    auto    --
Eth1/37       --                 xcvrAbsen 1         auto    auto    --
Eth1/38       --                 xcvrAbsen 1         auto    auto    --
Eth1/39       --                 xcvrAbsen 1         auto    auto    --
Eth1/40       ws-research01      connected 30        full    1000    1000base-T
Eth1/41       --                 xcvrAbsen 1         auto    auto    --
Eth1/42       --                 xcvrAbsen 1         auto    auto    --
Eth1/43       --                 xcvrAbsen 1         auto    auto    --
Eth1/44       --                 xcvrAbsen 1         auto    auto    --
Eth1/45       --                 xcvrAbsen 1         auto    auto    --
Eth1/46       --                 xcvrAbsen 1         auto    auto    --
Eth1/47       sre-laptop         notconnec 10        auto    auto    1000base-T
Eth1/48       uplink-fw01        connected trunk     full    25G     25Gbase-SR
 
sw-core01# show mac address-table
Legend: 
        * - primary entry, G - Gateway MAC, (R) - Routed MAC, O - Overlay MAC
        age - seconds since last seen,+ - primary entry using vPC Peer-Link,
        (T) - True, (F) - False, C - ControlPlane MAC, ~ - vsan
   VLAN     MAC Address      Type      age     Secure NTFY Ports
---------+-----------------+--------+---------+------+----+------------------
* 10       d094.66a1.1001    dynamic   0          F    F  Eth1/1
* 30       00e0.4c68.1a77    dynamic   0          F    F  Eth1/40
sw-core01# show lldp neighbors
Capability codes:
  (R) Router, (B) Bridge, (T) Telephone, (C) DOCSIS Cable Device
  (W) WLAN Access Point, (P) Repeater, (S) Station, (O) Other
Device ID            Local Intf      Hold-time  Capability  Port ID  
bmc-J7K2QX3          Eth1/1          120        S           d094.66a1.1001
ws-research01        Eth1/40         120        S           eno1
fw01                 Eth1/48         120        BR          Ethernet3
Total entries displayed: 3
sw-core01# 
```

### 31. Out-of-band management: giving the BMC an address
- VLAN10 for BMC doesn't have DHCP
- Set up IP for BMC manually (10.10.0.11)

### 32. Lab: give the BMC an address, then reach it
- Steps 1.4 & 1.5
  - Power the server on and press F2 when the POST screen appears.
  - Go to BMC Settings → Network.
  - Disable DHCP, enter IP 10.10.0.11, subnet 255.255.255.0, gateway 10.10.0.1.
  - Back → Finish → Yes to save.
  - Find the name of the network card.
  - Assign 10.10.0.100/24 and bring the card up.
  - Ping the BMC, then try HTTPS.
- From admin laptop
```bash
sre@sre-laptop:~/cluster-design$ ip -br link
lo              UNKNOWN       00:00:00:00:00:00 <LOOPBACK,UP,LOWER_UP> 
enp2s0          DOWN          3c:e9:f7:21:6b:0e <BROADCAST,MULTICAST> 
wlp3s0          DOWN          a4:c3:f0:8e:12:9d <NO-CARRIER,BROADCAST,MULTICAST,UP> 
sre@sre-laptop:~/cluster-design$ sudo ip addr add 10.10.0.100/24 dev enp2s0
sre@sre-laptop:~/cluster-design$ sudo ip link set enp2s0 up
sre@sre-laptop:~/cluster-design$ ip -br addr
lo              UNKNOWN       127.0.0.1/8 ::1/128 
enp2s0          UP            10.10.0.100/24 
wlp3s0          DOWN           
sre@sre-laptop:~/cluster-design$ ping -c 3 10.10.0.11
PING 10.10.0.11 (10.10.0.11) 56(84) bytes of data.
64 bytes from 10.10.0.11: icmp_seq=1 ttl=64 time=0.412 ms
64 bytes from 10.10.0.11: icmp_seq=2 ttl=64 time=0.371 ms
64 bytes from 10.10.0.11: icmp_seq=3 ttl=64 time=0.398 ms
--- 10.10.0.11 ping statistics ---
3 packets transmitted, 3 received, 0% packet loss, time 2004ms
rtt min/avg/max/mdev = 0.374/0.394/0.411/0.014 ms
sre@sre-laptop:~/cluster-design$ ping -c 3 10.10.0.11
PING 10.10.0.11 (10.10.0.11) 56(84) bytes of data.
64 bytes from 10.10.0.11: icmp_seq=1 ttl=64 time=0.412 ms
64 bytes from 10.10.0.11: icmp_seq=2 ttl=64 time=0.371 ms
64 bytes from 10.10.0.11: icmp_seq=3 ttl=64 time=0.398 ms
--- 10.10.0.11 ping statistics ---
3 packets transmitted, 3 received, 0% packet loss, time 2004ms
rtt min/avg/max/mdev = 0.374/0.394/0.411/0.014 ms
sre@sre-laptop:~/cluster-design$ curl --connect-timeout 5 -I https://10.10.0.11
curl: (60) SSL certificate problem: self-signed certificate
More details here: https://curl.se/docs/sslcerts.html
 
curl failed to verify the legitimacy of the server and therefore could not
establish a secure connection to it. To learn more about this situation and
how to fix it, please visit the web page mentioned above.
```

### 33. First BMC login and hardening
- Controlling BMC, we can turn the node on/off, and update firmware
- BMC account != Linux account

### 34. Lab: first BMC login, then harden it
- Step 1.6 and 1.7
  - Open https://10.10.0.11 on the BMC web screen.
  - Compare the certificate fingerprint, then continue.
  - Log in as root with the label password and change it.
  - Under BMC Settings → Users, create svc-maas with the Operator role.

<img src="./part34.png" height="400">

- BMC Settings → Services: disable IPMI over LAN and clear the SNMP community.
- Enter NTP 10.20.0.123, DNS 10.20.0.53, syslog 10.20.0.60.
- Maintenance → System Update: upgrade to the approved 7.10.50.00.
- Configuration → Virtual Console: open it once to prove the rescue path works.

### 35. HTTPS and the Redfish API
- In a certificate, two questions are made
  - CA signature -> who vouches?
  - SAN -> which names, addresses?
- Redfish: one web API on every modern BMC
- `curl -k` will skip the certificate check but do not use mostly

### 36. Lab: a trusted certificate and a Redfish check
- Step 1.8
  - BMC Settings → SSL/TLS Certificate: generate a CSR whose SAN includes the BMC IP.
  - Send the CSR to the internal PKI, then upload the signed certificate.
  - Run the Redfish check from the laptop.
```bash
sre@sre-laptop:~/cluster-design$ curl --fail --show-error --cacert /etc/pki/bmc-ca.pem https://10.10.0.11/redfish/v1/
{"@odata.context":"/redfish/v1/$metadata#ServiceRoot.ServiceRoot","@odata.id":"/redfish/v1","@odata.type":"#ServiceRoot.v1_17_0.ServiceRoot","AccountService":{"@odata.id":"/redfish/v1/AccountService"},"Chassis":{"@odata.id":"/redfish/v1/Chassis"},"Id":"RootService","Managers":{"@odata.id":"/redfish/v1/Managers"},"Name":"Root Service","Oem":{"RefSys":{"@odata.type":"#RefSysServiceRoot.v1_0_0.RefSysServiceRoot","IsBranded":0,"ManagerMACAddress":"d0:94:66:a1:10:01","ServiceTag":"J7K2QX3"}},"Product":"Baseboard Management Controller","RedfishVersion":"1.20.1","SessionService":{"@odata.id":"/redfish/v1/SessionService"},"Systems":{"@odata.id":"/redfish/v1/Systems"},"UpdateService":{"@odata.id":"/redfish/v1/UpdateService"},"Vendor":"Reference Systems"}
sre@sre-laptop:~/cluster-design$ curl -s --cacert /etc/pki/bmc-ca.pem https://10.10.0.11/redfish/v1/ | jq .
{
  "@odata.context": "/redfish/v1/$metadata#ServiceRoot.ServiceRoot",
  "@odata.id": "/redfish/v1",
  "@odata.type": "#ServiceRoot.v1_17_0.ServiceRoot",
  "AccountService": {
    "@odata.id": "/redfish/v1/AccountService"
  },
  "Chassis": {
    "@odata.id": "/redfish/v1/Chassis"
  },
  "Id": "RootService",
  "Managers": {
    "@odata.id": "/redfish/v1/Managers"
  },
  "Name": "Root Service",
  "Oem": {
    "RefSys": {
      "@odata.type": "#RefSysServiceRoot.v1_0_0.RefSysServiceRoot",
      "IsBranded": 0,
      "ManagerMACAddress": "d0:94:66:a1:10:01",
      "ServiceTag": "J7K2QX3"
    }
  },
  "Product": "Baseboard Management Controller",
  "RedfishVersion": "1.20.1",
  "SessionService": {
    "@odata.id": "/redfish/v1/SessionService"
  },
  "Systems": {
    "@odata.id": "/redfish/v1/Systems"
  },
  "UpdateService": {
    "@odata.id": "/redfish/v1/UpdateService"
  },
  "Vendor": "Reference Systems"
}
sre@sre-laptop:~/cluster-design$ curl --fail --show-error --cacert /etc/pki/bmc-ca.pem https://10.10.0.11/redfish/v1/Systems # this must fail
curl: (22) The requested URL returned error: 401
```

### 37. Lab: the other five servers, from the canary
- Step 1.9
  - Rack screen: rack and cable the other five servers.
  - Switch: assign VLANs to their ports and describe each port.
  - Laptop: read the script, then run the BMC baseline.
```bash
# In the switch
sw-core01# configure terminal
Enter configuration commands, one per line. End with CNTL/Z.
sw-core01(config)# interface ethernet 1/4, ethernet 1/7, ethernet 1/10, ethernet 1/13, ethernet 1/16
sw-core01(config-if-range)# switchport mode access
sw-core01(config-if-range)# switchport access vlan 10
sw-core01(config-if-range)# interface ethernet 1/5, ethernet 1/8, ethernet 1/11, ethernet 1/14, ethernet 1/17
sw-core01(config-if-range)# switchport mode access
sw-core01(config-if-range)# switchport access vlan 40
sw-core01(config-if-range)# interface ethernet 1/6, ethernet 1/9, ethernet 1/12, ethernet 1/15, ethernet 1/18
sw-core01(config-if-range)# switchport mode access
sw-core01(config-if-range)# switchport access vlan 30
sw-core01(config-if-range)# interface Ethernet1/4
sw-core01(config-if)# description gpu02-bmc
sw-core01(config-if)# interface Ethernet1/5
sw-core01(config-if)# description gpu02-pxe
sw-core01(config-if)# interface Ethernet1/6
sw-core01(config-if)# description gpu02-data
sw-core01(config-if)# interface Ethernet1/7
sw-core01(config-if)# description gpu03-bmc
sw-core01(config-if)# interface Ethernet1/8
sw-core01(config-if)# description gpu03-pxe
sw-core01(config-if)# interface Ethernet1/9
sw-core01(config-if)# description gpu03-data
sw-core01(config-if)# interface Ethernet1/10
sw-core01(config-if)# interface Ethernet1/10
sw-core01(config-if)# description gpu04-bmc
sw-core01(config-if)# description gpu04-bmc
sw-core01(config-if)# description gpu04-bmc
sw-core01(config-if)# description gpu04-bmc
sw-core01(config-if)# interface Ethernet1/11
sw-core01(config-if)# description gpu04-pxe
sw-core01(config-if)# interface Ethernet1/12
sw-core01(config-if)# description gpu04-data
sw-core01(config-if)# interface Ethernet1/13
sw-core01(config-if)# description storage01-bmc
sw-core01(config-if)# interface Ethernet1/14
sw-core01(config-if)# description storage01-pxe
sw-core01(config-if)# interface Ethernet1/15
sw-core01(config-if)# description storage01-data
sw-core01(config-if)# interface Ethernet1/16
sw-core01(config-if)# description mgmt01-bmc
sw-core01(config-if)# interface Ethernet1/17
sw-core01(config-if)# description mgmt01-pxe
sw-core01(config-if)# interface Ethernet1/18
sw-core01(config-if)# description mgmt01-data
sw-core01(config-if)# end
sw-core01# show mac address-table
Legend: 
        * - primary entry, G - Gateway MAC, (R) - Routed MAC, O - Overlay MAC
        age - seconds since last seen,+ - primary entry using vPC Peer-Link,
        (T) - True, (F) - False, C - ControlPlane MAC, ~ - vsan
   VLAN     MAC Address      Type      age     Secure NTFY Ports
---------+-----------------+--------+---------+------+----+------------------
* 10       d094.66a1.1001    dynamic   0          F    F  Eth1/1
* 10       d094.66a1.1002    dynamic   0          F    F  Eth1/4
* 10       d094.66a1.1003    dynamic   0          F    F  Eth1/7
* 10       d094.66a1.1004    dynamic   0          F    F  Eth1/10
* 10       d094.66a1.1005    dynamic   0          F    F  Eth1/13
* 10       d094.66a1.1006    dynamic   0          F    F  Eth1/16
* 10       3ce9.f721.6b0e    dynamic   0          F    F  Eth1/47
* 30       b8ce.f65d.0110    dynamic   0          F    F  Eth1/3
* 30       00e0.4c68.1a77    dynamic   0          F    F  Eth1/40
* 40       b496.91c2.01a0    dynamic   0          F    F  Eth1/2
# Now in the admin laptop
sre@sre-laptop:~/cluster-design$ cat ~/cluster-design/bin/bmc-baseline.sh
#!/usr/bin/env bash
# Apply the approved BMC baseline to the remaining nodes through Redfish: the steps done on gpu01 by hand.
# Usage: bin/bmc-baseline.sh --nodes gpu02,gpu03,...   (reads assets.csv; gpu01 is the canary)
# Credentials come from the vault (never from this file, argv or Git).
set -euo pipefail
[ "${1:-}" = --nodes ] && [ -n "${2:-}" ] || {
  echo "usage: bmc-baseline.sh --nodes gpu02,gpu03,...   (reads assets.csv, credentials from vault)"; exit 64; }
case ",$2," in *,gpu01,*) echo "bmc-baseline.sh: gpu01 is the canary and must be configured by hand first; remove it from --nodes"
  exit 64 ;; esac
CA=/etc/pki/bmc-ca.pem  FW=7.10.50.00  M=redfish/v1/Managers/BMC.Embedded.1  ok=0  bad=0
col() { awk -F, -v n="$1" -v c="$2" '$1==n{print $c}' assets.csv; }   # col <server> 5 = BMC IP, 3 = Service Tag
rf()  { curl --fail --silent --show-error --connect-timeout 5 -H "X-Auth-Token: $tok" "$@"; }
js()  { jq -n "$@"; }                                                   # build a JSON body
 
passed() {   # read the baseline back; --cacert works only once the CA-signed certificate (IP in its SAN) is in
  local ip; ip=$(col "$1" 5); tok=$(vault read -field=session "bmc/$1/root")
  rf --cacert "$CA" "https://$ip/redfish/v1/AccountService/Accounts?\$expand=." |
    jq -e 'any(.Members[]; .UserName == "svc-maas")' >/dev/null &&
  rf --cacert "$CA" "https://$ip/$M" | jq -e --arg fw "$FW" '.FirmwareVersion == $fw' >/dev/null &&
  rf --cacert "$CA" "https://$ip/$M/Attributes" | jq -e '.Attributes | ."IPMILan.1.Enable" == "Disabled"
    and ."SNMP.1.AgentCommunity" == "" and ."NTPConfigGroup.1.NTP1" != ""' >/dev/null
}
passed gpu01 || { echo "bmc-baseline.sh: refusing to run: canary gpu01 has not passed the BMC baseline"
  echo "  required on gpu01: rotated root password, role account, IPMI-over-LAN off, SNMP public off,"
  echo "  NTP set, approved firmware $FW, CA-signed certificate with IP SAN"; exit 1; }
 
for node in ${2//,/ }; do
  ip=$(col "$node" 5); t="[$node]"
  nc -z -w 5 "$ip" 443 || { echo "$t ERROR: $ip:443 unreachable (connect timeout after 5s)"; bad=$((bad+1)); continue; }
  # First contact: the factory certificate is self-signed. --insecure skips only the CA check;
  # --pinnedpubkey still refuses every key except the one recorded from the server's label sheet.
  tok=$(vault read -field=session "bmc/$node/bootstrap")
  B=(--insecure --pinnedpubkey "sha256//$(vault read -field=pubkey "bmc/$node/label")")
  rf "${B[@]}" "https://$ip/redfish/v1/" >/dev/null
  echo "$t $ip  redfish reachable, bootstrap fingerprint matches label sheet ($(col "$node" 3))"
  rf "${B[@]}" -X PATCH "https://$ip/redfish/v1/AccountService/Accounts/2" -d @<(vault read -format=json "bmc/$node/root")
  echo "$t root password rotated -> vault:bmc/$node/root"
  rf "${B[@]}" -X POST "https://$ip/redfish/v1/AccountService/Accounts" -d '{"UserName":"svc-maas","RoleId":"Operator"}'
  echo "$t account svc-maas (Operator) created"
  rf "${B[@]}" -X PATCH "https://$ip/$M/Attributes" -d '{"Attributes":{"IPMILan.1.Enable":"Disabled",
    "SNMP.1.AgentCommunity":"", "NTPConfigGroup.1.NTP1":"10.20.0.123", "IPv4Static.1.DNS1":"10.20.0.53",
    "SysLog.1.Server1":"10.20.0.60"}}'
  echo "$t IPMI-over-LAN disabled, SNMP community 'public' removed"
  echo "$t NTP 10.20.0.123  DNS 10.20.0.53  syslog 10.20.0.60"
  # A new key pair on the BMC, a CSR with the IP in its SAN, signed by the internal CA, installed.
  csr=$(rf "${B[@]}" -X POST "https://$ip/redfish/v1/CertificateService/Actions/CertificateService.GenerateCSR" \
    -d "$(js --arg cn "$node-bmc.oob.lab.internal" --arg ip "$ip" --arg c "/$M/NetworkProtocol/HTTPS/Certificates" \
          '{CommonName: $cn, AlternativeNames: [$cn, $ip], CertificateCollection: {"@odata.id": $c}}')" | jq -r .CSRString)
  crt=$(vault write -field=certificate pki/sign/bmc csr="$csr" ip_sans="$ip")
  rf "${B[@]}" -X POST "https://$ip/redfish/v1/CertificateService/Actions/CertificateService.ReplaceCertificate" \
    -d "$(js --arg c "$crt" --arg u "/$M/NetworkProtocol/HTTPS/Certificates/1" \
          '{CertificateString: $c, CertificateType: "PEM", CertificateUri: {"@odata.id": $u}}')"
  echo "$t CSR signed by lab-internal-ca, certificate installed (SAN IP:$ip)"
  # From here on no --insecure: every call checks the new certificate against the CA file.
  tok=$(vault read -field=session "bmc/$node/root")
  old=$(rf --cacert "$CA" "https://$ip/$M" | jq -r .FirmwareVersion); SECONDS=0
  rf --cacert "$CA" -X POST "https://$ip/redfish/v1/UpdateService/Actions/UpdateService.SimpleUpdate" \
    -d "{\"ImageURI\":\"https://repo.lab.internal/fw/bmc-fw-$FW.bin\"}" >/dev/null
  sleep 60; until rf --cacert "$CA" "https://$ip/$M" >/dev/null 2>&1; do sleep 15; done   # BMC reboots on new firmware
  echo "$t firmware $old -> $FW staged, BMC rebooting ... back after $((SECONDS / 60))m$((SECONDS % 60))s"
  if passed "$node"; then echo "$t OK"; ok=$((ok + 1)); else echo "$t ERROR: baseline not confirmed"; bad=$((bad + 1)); fi
done
echo; echo "summary: $ok ok, $bad failed"; [ "$bad" -eq 0 ]
```

### 38. The wall, and a test that must fail
- ACL: access control list


### 39. Lab: the wall, and a test that must fail
- Step 1.10
  - Researcher session: try to reach the BMC before the ACL exists.
  - Switch: create the ACL, attach it to Vlan30, enable DHCP snooping, save.
  - Researcher session: try again. It must be blocked.
```bash
# Research workstation
mei@ws-research01:~$ curl --connect-timeout 5 --cacert /etc/pki/bmc-ca.pem -I https://10.10.0.11
HTTP/1.1 200 OK
Strict-Transport-Security: max-age=63072000
X-Frame-Options: SAMEORIGIN
X-Content-Type-Options: nosniff
Cache-Control: no-store
Content-Type: text/html
OData-Version: 4.0
Date: Tue, 10 Nov 2026 03:20:01 GMT
# Switch
sw-core01# configure terminal
Enter configuration commands, one per line. End with CNTL/Z.
sw-core01(config)# ip access-list RESEARCH_IN
sw-core01(config-acl)# statistics per-entry
sw-core01(config-acl)# deny ip 10.30.0.0/24 10.10.0.0/24
sw-core01(config-acl)# deny tcp 10.30.0.0/24 10.20.0.0/24 eq 22
sw-core01(config-acl)# permit ip any any
sw-core01(config-acl)# interface Vlan30
sw-core01(config-if)# ip access-group RESEARCH_IN in
sw-core01(config-if)# feature dhcp
sw-core01(config-if)# ip dhcp snooping
sw-core01(config-if)# ip dhcp snooping vlan 40
sw-core01(config-if)# interface Ethernet1/17
sw-core01(config-if)# description mgmt01-pxe
sw-core01(config-if)# ip dhcp snooping trust
sw-core01(config-if)# end
sw-core01# copy running-config startup-config
[########################################] 100%
Copy complete, now saving to disk (please wait)...
Copy complete.
# Research workstation
mei@ws-research01:~$ ping -c 3 10.10.0.11
PING 10.10.0.11 (10.10.0.11) 56(84) bytes of data.
From 10.30.0.1 icmp_seq=1 Packet filtered
From 10.30.0.1 icmp_seq=2 Packet filtered
From 10.30.0.1 icmp_seq=3 Packet filtered
--- 10.10.0.11 ping statistics ---
3 packets transmitted, 0 received, +3 errors, 100% packet loss, time 2045ms
mei@ws-research01:~$ curl --connect-timeout 5 --cacert /etc/pki/bmc-ca.pem -I https://10.10.0.11
curl: (28) Failed to connect to 10.10.0.11 port 443 after 5002 ms: Timeout was reached
# Switch
sw-core01# show access-lists
IP access list RESEARCH_IN
        statistics per-entry
        10 deny ip 10.30.0.0/24 10.10.0.0/24 [match=4]
        20 deny tcp 10.30.0.0/24 10.20.0.0/24 eq 22 [match=0]
        30 permit ip any any [match=0] 
```
- Gate 1: conditions to move on to OS installation
Network / BMC acceptance checklist · 6/6
  - Serial, MAC, rack position and switch port confirmed
  - BMC has its own credentials, trusted HTTPS/TLS and approved firmware
  - BMC reachable only from the approved management network
  - PXE VLAN has one valid DHCP source and no conflict
  - DNS, NTP, routes and ACLs checked
  - Rescue console access works when the OS or network fails

### 40. Section 4 recap: cabled, switched, and under control

### Quiz 4: Section 4 quiz: cabling, the switch and the BMC

## Section 5: Network install: PXE, MAAS, and Ubuntu

### 41. The management server, from a verified image
- Checked image -> mgmt01 -> MAAS -> nodes
- Access port vs trunk
  - Access port: one VLAN, untagged frames
  - Trunk: multiple VLANs in a single port, tagged frames

### 42. Lab: mgmt01 from a verified image, and six trunks
- Step 2.1 & 2.2
  - On the laptop, verify the ISO checksum.
  - On the mgmt01 console: map the ISO, set one-time boot, power on.
  - Go through the installer screens, confirm the storage layout, and reboot when it says Installation complete!
```bash
sre@sre-laptop:~/cluster-design$ cd ~/iso && ls -l
total 3137764
-rw-r--r-- 1 sre sre        103 Nov 10 08:41 SHA256SUMS
-rw-r--r-- 1 sre sre 3213064192 Nov 10 08:41 ubuntu-24.04.3-live-server-amd64.iso
sre@sre-laptop:~/iso$ sha256sum -c SHA256SUMS
ubuntu-24.04.3-live-server-amd64.iso: OK
```  
- Turn the six NIC1 ports into trunks: native 40, allowed 20 and 40.
- Check one port, then save.  
```bash
sw-core01# configure terminal
Enter configuration commands, one per line. End with CNTL/Z.
sw-core01(config)# ip access-list RESEARCH_IN
sw-core01(config-acl)# statistics per-entry
sw-core01(config-acl)# deny ip 10.30.0.0/24 10.10.0.0/24
sw-core01(config-acl)# deny tcp 10.30.0.0/24 10.20.0.0/24 eq 22
sw-core01(config-acl)# permit ip any any
sw-core01(config-acl)# interface Vlan30
sw-core01(config-if)# ip access-group RESEARCH_IN in
sw-core01(config-if)# feature dhcp
sw-core01(config-if)# ip dhcp snooping
sw-core01(config-if)# ip dhcp snooping vlan 40
sw-core01(config-if)# interface Ethernet1/17
sw-core01(config-if)# description mgmt01-pxe
sw-core01(config-if)# ip dhcp snooping trust
sw-core01(config-if)# end
sw-core01# copy running-config startup-config
[########################################] 100%
Copy complete, now saving to disk (please wait)...
Copy complete.
sw-core01# show access-lists
IP access list RESEARCH_IN
        statistics per-entry
        10 deny ip 10.30.0.0/24 10.10.0.0/24 [match=4]
        20 deny tcp 10.30.0.0/24 10.20.0.0/24 eq 22 [match=0]
        30 permit ip any any [match=0]
sw-core01# configure terminal
Enter configuration commands, one per line. End with CNTL/Z.
sw-core01(config)# interface ethernet 1/2, ethernet 1/5, ethernet 1/8, ethernet 1/11, ethernet 1/14, ethernet 1/17
sw-core01(config-if-range)# switchport mode trunk
sw-core01(config-if-range)# switchport trunk native vlan 40
sw-core01(config-if-range)# switchport trunk allowed vlan 20,40
sw-core01(config-if-range)# end
sw-core01# show running-config interface Ethernet1/2
 
!Command: show running-config interface Ethernet1/2
!Running configuration last done at: Tue Nov 10 03:48:11 2026
!Time: Tue Nov 10 03:48:11 2026
 
version 10.4(5) Bios:version 01.11 
 
interface Ethernet1/2
  description gpu01-pxe
  switchport mode trunk
  switchport trunk native vlan 40
  switchport trunk allowed vlan 20,40
  no shutdown
 
sw-core01# copy running-config startup-config
[########################################] 100%
Copy complete, now saving to disk (please wait)...
Copy complete.
sw-core01# 
```

### 43. MAAS: images, keys and DHCP on the provisioning network
- MAAS: Metal As A Service (mgmt01)
  - Region controller: web screen, RDBM
  - Rack controller: DHCP, boot files, images
- MAAS can wipe, install, switch off nodes
  - Plain http today
- MAAS ID != VLAN number  

### 44. Lab: install MAAS, then images, a key and DHCP
- Steps 2.3 & 2.4
  - Install the MAAS snap and PostgreSQL.
  - Create the database role and database.
  - Initialise MAAS as region+rack, create the admin, log the CLI in.
- On mgm01 node
```bash
ops@mgmt01:~$ sudo snap install maas --channel=3.8/stable
Download snap "maas" (39821) from channel "3.8/stable" [from the internal snap store proxy]
maas (3.8/stable) 3.8.0-17741-g.1d5a0c0e2 from Canonical✓ installed
ops@mgmt01:~$ sudo apt install -y postgresql
Reading package lists... Done
Building dependency tree... Done
Reading state information... Done
The following NEW packages will be installed:
  postgresql postgresql-16 postgresql-client-16 postgresql-common
Get:1 http://mirror.lab.internal/ubuntu noble-updates/main amd64 postgresql [fetched from the internal mirror]
Setting up postgresql ...
Processing triggers for man-db (2.12.0-4build2) ...
ops@mgmt01:~$ export DBPASS=$(vault kv get -field=password secret/maas/db)
ops@mgmt01:~$ sudo -i -u postgres psql -c "CREATE USER maas WITH ENCRYPTED PASSWORD '$DBPASS'"
CREATE ROLE
ops@mgmt01:~$ sudo -i -u postgres createdb -O maas maasdb
ops@mgmt01:~$ sudo maas init region+rack --database-uri "postgres://maas:$DBPASS@localhost/maasdb"
MAAS has been set up.
 
If you want to configure external authentication or use
MAAS with Canonical RBAC, please run
 
  sudo maas configauth
 
To create admins when not using external authentication, run
 
  sudo maas createadmin
 
ops@mgmt01:~$ unset DBPASS
ops@mgmt01:~$ sudo maas createadmin --username admin --password "$(vault kv get -field=password secret/maas/admin)" --email sre@lab.internal
ops@mgmt01:~$ sudo maas apikey --username admin > ~/.maas-api-key
ops@mgmt01:~$ PROFILE=admin
ops@mgmt01:~$ maas login $PROFILE http://10.20.0.41:5240/MAAS/api/2.0/ $(cat ~/.maas-api-key)
 
You are now logged in to the MAAS server at
http://10.20.0.41:5240/MAAS/api/2.0/ with the profile name 'admin'.
 
For help with the available commands, try:
 
  maas admin --help
 
ops@mgmt01:~$ sudo maas status
Service          Startup   Current   Since
agent            enabled   active    today at 02:41 UTC
apiserver        enabled   active    today at 02:41 UTC
bind9            enabled   active    today at 02:41 UTC
dhcpd            enabled   inactive  -
dhcpd6           disabled  inactive  -
http             enabled   active    today at 02:41 UTC
ntp              enabled   active    today at 02:41 UTC
proxy            enabled   active    today at 02:41 UTC
regiond          enabled   active    today at 02:41 UTC
syslog           enabled   active    today at 02:41 UTC
temporal         enabled   active    today at 02:41 UTC
```
- Import the Ubuntu 24.04 image and register an SSH key.
- Create a dynamic range on 10.40.0.0/24.
- Look up the fabric and rack controller IDs, then enable DHCP.
```bash
ops@mgmt01:~$ maas $PROFILE boot-resources import
Success.
Machine-readable output follows:
Import of boot resources started
ops@mgmt01:~$ maas $PROFILE boot-resources read | jq -r '.[].name'
Success.
Machine-readable output follows:
ubuntu/noble
ops@mgmt01:~$ ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519 -N ""
Generating public/private ed25519 key pair.
Your identification has been saved in /home/ops/.ssh/id_ed25519
Your public key has been saved in /home/ops/.ssh/id_ed25519.pub
The key fingerprint is:
SHA256:Qm7xT2vLc9RbN4wZk8HdP3sYfJg5uEa1oXkN6tVwB0R ops@mgmt01
ops@mgmt01:~$ maas $PROFILE sshkeys create key="$(cat ~/.ssh/id_ed25519.pub)"
Success.
Machine-readable output follows:
{
    "id": 1,
    "key": "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIK7mQ2xWv9bLr4TnZc8HdP3sYfJg5uEa1oXkN6tVwB0R ops@mgmt01",
    "keysource": "",
    "resource_uri": "/MAAS/api/2.0/account/prefs/sshkeys/1/"
}
ops@mgmt01:~$ maas $PROFILE subnets read | jq -r '.[] | [.cidr, .vlan.vid, .vlan.dhcp_on] | @tsv'
Success.
Machine-readable output follows:
10.10.0.0/24	10	false # the last column is for DHCP
10.20.0.0/24	20	false
10.30.0.0/24	30	false
10.40.0.0/24	40	false
ops@mgmt01:~$ maas $PROFILE ipranges create type=dynamic start_ip=10.40.0.100 end_ip=10.40.0.199
Success.
Machine-readable output follows:
{
    "id": 1,
    "type": "dynamic",
    "start_ip": "10.40.0.100",
    "end_ip": "10.40.0.199",
    "subnet": {
        "cidr": "10.40.0.0/24"
    }
}
ops@mgmt01:~$ FABRIC_ID=$(maas $PROFILE subnet read 10.40.0.0/24 | jq -r .vlan.fabric_id)
ops@mgmt01:~$ RACK_ID=$(maas $PROFILE rack-controllers read | jq -r '.[0].system_id')
ops@mgmt01:~$ echo "fabric=$FABRIC_ID rack=$RACK_ID"
fabric=0 rack=m9zc4a
ops@mgmt01:~$ maas $PROFILE vlan update $FABRIC_ID 40 dhcp_on=True primary_rack=$RACK_ID
Success.
Machine-readable output follows:
{
    "id": 5004,
    "vid": 40,
    "name": "PROVISIONING",
    "fabric": "fabric-0",
    "fabric_id": 0,
    "dhcp_on": true,
    "primary_rack": "m9zc4a",
    "mtu": 1500
}
ops@mgmt01:~$ sudo maas status
Service          Startup   Current   Since
agent            enabled   active    today at 02:41 UTC
apiserver        enabled   active    today at 02:41 UTC
bind9            enabled   active    today at 02:41 UTC
dhcpd            enabled   active    today at 03:02 UTC
dhcpd6           disabled  inactive  -
http             enabled   active    today at 02:41 UTC
ntp              enabled   active    today at 02:41 UTC
proxy            enabled   active    today at 02:41 UTC
regiond          enabled   active    today at 02:41 UTC
syslog           enabled   active    today at 02:41 UTC
temporal         enabled   active    today at 02:41 UTC
```

### 45. Enlist and commission: let the server describe itself
- A server's life in MAAS
  - New -> commissioning -> ready -> deploying -> deployed
- Commissioning: count, test, compare
- Who may switch the server on:
  - MAAS -> Redfish -> BMC -> node on/off
  - Not by root but by svc-maas, Operator
- If one out of 4 gpus not working, then commissioning fails
  - Server waits until the HW problem is fixed
- Network boot trusts the first answer
  - Not encrypted

### 46. Lab: enlist gpu01, then commission it
- Steps 2.5 and 2.6
  - BMC Dashboard: set Next boot to PXE (one time), then Power cycle.
  - Watch the Server console.
  - On mgmt01: list machines, keep the system ID, rename the machine to gpu01.
```bash
ops@mgmt01:~$ maas $PROFILE machines read | jq -r '.[] | [.hostname, .system_id, .status_name] | @tsv'
Success.
Machine-readable output follows:
sunny-crab	x7k3pq	New
ops@mgmt01:~$ SYSTEM_ID=$(maas $PROFILE machines read | jq -r '.[0].system_id')
ops@mgmt01:~$ echo $SYSTEM_ID
x7k3pq
ops@mgmt01:~$ maas $PROFILE machine update $SYSTEM_ID hostname=gpu01 | jq -r .fqdn
Success.
Machine-readable output follows:
gpu01.lab.internal
```
- Give MAAS the Redfish power parameters for gpu01.
- Start commissioning and poll the status until it is Ready.
- On the MAAS screen, compare what was found with what was ordered.
```bash
ops@mgmt01:~$ maas $PROFILE machine update $SYSTEM_ID power_type=redfish power_parameters_power_address=10.10.0.11 power_parameters_power_user=svc-maas power_parameters_power_pass=$(vault kv get -field=password secret/bmc/gpu01/svc-maas) | jq -r .power_type
Success.
Machine-readable output follows:
redfish
ops@mgmt01:~$ maas $PROFILE machine commission $SYSTEM_ID | jq -r .status_name
Success.
Machine-readable output follows:
Commissioning
ops@mgmt01:~$ maas $PROFILE machine read $SYSTEM_ID | jq -r .status_name
Success.
Machine-readable output follows:
Commissioning
ops@mgmt01:~$ maas $PROFILE machine read $SYSTEM_ID | jq -r .status_name
Success.
Machine-readable output follows:
Commissioning
ops@mgmt01:~$ maas $PROFILE machine read $SYSTEM_ID | jq -r .status_name
Success.
Machine-readable output follows:
Ready
ops@mgmt01:~$ maas $PROFILE machine read $SYSTEM_ID | jq .hardware_info
Success.
Machine-readable output follows:
{
  "system_vendor": "Reference Systems",
  "system_product": "RS-4200 G2",
  "system_serial": "J7K2QX3",
  "gpu_count": 4
}
```  

<img src="./part46.png" height="400">

### 47. Disk layout and deployment
- gpu01 has following disks
  - Two of SSD 960 GB: RAID for OS
  - 8 of NVME for scratch data
- Unique identifier of disk: WWN(World Wide Number)
  - In MAAS, do not describe disk by /dev/sda or sdb as they may switch over. Use WWN

### 48. Lab: mirror the system disks, then deploy
- Step 2.7 & 2.8
  - List the block devices with model, serial and size.
  - On the MAAS screen, select gpu01 and mirror the two SSDs for the OS.
- Now let MAAS install Ubuntu 24.0.4 on gpu01 and boot into it
  - Read the user-data file.
  - Deploy noble with that user-data and poll until Deployed.
```bash
ops@mgmt01:~$ cat ~/maas/user-data.yaml
#cloud-config
timezone: Etc/UTC
 
package_update: false
 
packages:
  - chrony
  - curl
  - ca-certificates
 
write_files:
  - path: /etc/issue.net
    owner: root:root
    permissions: '0644'
    content: |
      Authorized access only.
      Activity may be logged.
ops@mgmt01:~$ maas $PROFILE machine deploy $SYSTEM_ID osystem=ubuntu distro_series=noble user_data=$(base64 -w0 ~/maas/user-data.yaml) | jq -r .status_name
Success.
Machine-readable output follows:
Deploying
ops@mgmt01:~$ maas $PROFILE machine read $SYSTEM_ID | jq -r .status_name
Success.
Machine-readable output follows:
Deploying # still working
ops@mgmt01:~$ maas $PROFILE machine read $SYSTEM_ID | jq -r .status_name
Success.
Machine-readable output follows:
Deploying # still working
ops@mgmt01:~$ maas $PROFILE machine read $SYSTEM_ID | jq -r .status_name
Success.
Machine-readable output follows:
Deployed # completed now ~ took 12min
```

### 49. First login, then the other servers
- From mgmt01, ssh into gpu01
- Seven checks
  - System
  - Addresses
  - DNS
  - md0 on /
  - clock
  - cloud-init
  - 0-failed

### 50. Lab: first login, seven checks, and four more servers
- Step 2.9 & 2.10
  - Open the Server console and read the host key fingerprint.
  - ssh from mgmt01, compare, answer yes.
  - Run the checks, read the network setup MAAS wrote, then exit.
```bash
ops@mgmt01:~$ ssh ubuntu@10.20.0.11
The authenticity of host '10.20.0.11 (10.20.0.11)' can't be established.
ED25519 key fingerprint is SHA256:J7K2QX3u8Xw2LrN5cQzT7bVk1mHdJ4pYfGs9eAo6RtZ.
This key is not known by any other names.
Are you sure you want to continue connecting (yes/no/[fingerprint])? 
yes
Warning: Permanently added '10.20.0.11' (ED25519) to the list of known hosts.
Welcome to Ubuntu 24.04.3 LTS (GNU/Linux 6.8.0-87-generic x86_64)
 
 * Documentation:  https://help.ubuntu.com
 
  System information as of Tue, 10 Nov 2026 04:49:24 UTC
 
  System load:  0.08               Processes:             612
  Usage of /:   0.9% of 879.05GB   Users logged in:       0
  Memory usage: 1%                 IPv4 address for eno1.20: 10.20.0.11
 
Last login: never
ubuntu@gpu01:~$ cat /etc/os-release
PRETTY_NAME="Ubuntu 24.04.3 LTS"
NAME="Ubuntu"
VERSION_ID="24.04"
VERSION="24.04.3 LTS (Noble Numbat)"
VERSION_CODENAME=noble
ID=ubuntu
ID_LIKE=debian
UBUNTU_CODENAME=noble
ubuntu@gpu01:~$ hostnamectl
 Static hostname: gpu01
       Icon name: computer-server
         Chassis: server
      Machine ID: 4f0cx7k3pq9a7e41d2b6c35e08d1f7a2c4
         Boot ID: 9b27c1e4x7k3pq4a80b1d6f3e2c5a7
Operating System: Ubuntu 24.04.3 LTS
          Kernel: Linux 6.8.0-87-generic
    Architecture: x86-64
 Hardware Vendor: Reference Systems
  Hardware Model: RS-4200 G2
Firmware Version: 2.4.4
ubuntu@gpu01:~$ uname -r
6.8.0-87-generic
ubuntu@gpu01:~$ ip -br addr
lo              UNKNOWN       127.0.0.1/8 ::1/128 
eno1            UP            10.40.0.11/24 
eno2            UP            10.30.0.11/24 
eno1.20@eno1    UP            10.20.0.11/24 
ens3f0np0       DOWN           
ens3f1np1       DOWN           
ubuntu@gpu01:~$ sudo cat /etc/netplan/50-cloud-init.yaml
# This file is generated from information provided by the datasource (MAAS). Changes
# to it will not persist across an instance reboot.
network:
  version: 2
  ethernets:
    eno1:
      match:
        macaddress: b4:96:91:c2:01:a0
      addresses: [10.40.0.11/24]
      mtu: 1500
    eno2:
      match:
        macaddress: b8:ce:f6:5d:01:10
      addresses: [10.30.0.11/24]
  vlans:
    eno1.20:
      id: 20
      link: eno1
      addresses: [10.20.0.11/24]
      routes:
        - to: default
          via: 10.20.0.1
      nameservers:
        addresses: [10.20.0.53]
        search: [lab.internal]
ubuntu@gpu01:~$ ip route
default via 10.20.0.1 dev eno1.20 proto static 
10.20.0.0/24 dev eno1.20 proto kernel scope link src 10.20.0.11 
10.30.0.0/24 dev eno2 proto kernel scope link src 10.30.0.11 
10.40.0.0/24 dev eno1 proto kernel scope link src 10.40.0.11 
ubuntu@gpu01:~$ resolvectl status
Global
         Protocols: -LLMNR -mDNS -DNSOverTLS DNSSEC=no/unsupported
  resolv.conf mode: stub
 
Link 2 (eno1)
    Current Scopes: none
 
Link 3 (eno2)
    Current Scopes: none
 
Link 4 (eno1.20)
    Current Scopes: DNS
         Protocols: +DefaultRoute -LLMNR -mDNS -DNSOverTLS DNSSEC=no/unsupported
Current DNS Server: 10.20.0.53
       DNS Servers: 10.20.0.53
        DNS Domain: lab.internal
ubuntu@gpu01:~$ lsblk
NAME        SIZE TYPE  FSTYPE            MOUNTPOINTS
sda       894.3G disk
├─sda1      512M part  vfat              /boot/efi
└─sda2    893.8G part  linux_raid_member
  └─md0   893.6G raid1 ext4              /
sdb       894.3G disk
├─sdb1      512M part  vfat
└─sdb2    893.8G part  linux_raid_member
  └─md0   893.6G raid1 ext4              /
nvme0n1     3.5T disk
nvme1n1     3.5T disk
nvme2n1     3.5T disk
nvme3n1     3.5T disk
nvme4n1     3.5T disk
nvme5n1     3.5T disk
nvme6n1     3.5T disk
nvme7n1     3.5T disk
ubuntu@gpu01:~$ findmnt
TARGET                 SOURCE                 FSTYPE   OPTIONS
/                      /dev/md0               ext4     rw,relatime
├─/sys                 sysfs                  sysfs    rw,nosuid,nodev,noexec,relatime
├─/proc                proc                   proc     rw,nosuid,nodev,noexec,relatime
├─/dev                 udev                   devtmpfs rw,nosuid,relatime,size=263975732k
├─/run                 tmpfs                  tmpfs    rw,nosuid,nodev,noexec,relatime,size=52806684k
└─/boot/efi            /dev/sda1              vfat     rw,relatime,fmask=0077,dmask=0077
ubuntu@gpu01:~$ timedatectl
               Local time: Tue 2026-11-10 04:50:34 UTC
           Universal time: Tue 2026-11-10 04:50:34 UTC
                 RTC time: Tue 2026-11-10 04:50:34
                Time zone: Etc/UTC (UTC, +0000)
System clock synchronized: yes
              NTP service: active
          RTC in local TZ: no
ubuntu@gpu01:~$ chronyc sources -v
 
  .-- Source mode  '^' = server, '=' = peer, '#' = local clock.
 / .- Source state '*' = current best, '+' = combined, '-' = not combined,
| /             'x' = may be in error, '~' = too variable, '?' = unusable.
||                                                 .- xxxx [ yyyy ] +/- zzzz
||      Reachability register (octal) -.           |  xxxx = adjusted offset,
||      Log2(Polling interval) --.      |          |  yyyy = measured offset,
||                                \     |          |  zzzz = estimated error.
||                                 |    |           \
MS Name/IP address         Stratum Poll Reach LastRx Last sample
===============================================================================
^* ntp1.lab.internal             2   6   377    41    +12us[  +19us] +/-  412us
^+ mgmt01.lab.internal           3   6   377    39    -31us[  -24us] +/- 1203us
ubuntu@gpu01:~$ cloud-init status --long
status: done
extended_status: done
boot_status_code: enabled-by-generator
last_update: Tue, 10 Nov 2026 04:50:48 +0000
detail: DataSourceMAAS [http://10.40.0.2:5248/MAAS/metadata/]
errors: []
recoverable_errors: {}
ubuntu@gpu01:~$ systemctl --failed
  UNIT LOAD ACTIVE SUB DESCRIPTION
 
0 loaded units listed.
ubuntu@gpu01:~$ exit
logout
Connection to 10.20.0.11 closed.
ops@mgmt01:~$ 
```
- Read the script, then register gpu02–04 and storage01.
- Poll until all are Ready.
- Deploy them and poll until all are Deployed.
```bash
ops@mgmt01:~$ cat ~/maas/add-machines.sh
#!/usr/bin/env bash
# Register the remaining servers in MAAS by MAC address. MAAS commissions them automatically.
set -euo pipefail
# The canary first: gpu01 must have passed commissioning before any batch runs.
c=$(maas admin machines read | jq -r '.[] | select(.hostname=="gpu01") | .status_name')
[[ $c == Ready || $c == Deployed ]] || { echo "add-machines.sh: refusing: canary gpu01 must be Ready or Deployed first (now: ${c:-not enlisted})"; exit 1; }
tail -n +2 ~/cluster-design/assets.csv | while IFS=, read -r host rack tag role bmc os bmcmac pxemac _; do
  [[ $host == gpu01 || $host == mgmt01 ]] && continue
  maas admin machines create architecture=amd64 hostname="$host" mac_addresses="$pxemac" \
    power_type=redfish power_parameters_power_address="$bmc" power_parameters_power_user=svc-maas \
    power_parameters_power_pass="$(vault kv get -field=password "secret/bmc/$host/svc-maas")"
done
ops@mgmt01:~$ ./maas/add-machines.sh
[gpu02] machines create mac=b4:96:91:c2:02:a0 power=redfish@10.10.0.12 -> b4mw9d Commissioning
[gpu03] machines create mac=b4:96:91:c2:03:a0 power=redfish@10.10.0.13 -> r8fn2c Commissioning
[gpu04] machines create mac=b4:96:91:c2:04:a0 power=redfish@10.10.0.14 -> h6ty5s Commissioning
[storage01] machines create mac=b4:96:91:c2:05:a0 power=redfish@10.10.0.31 -> q3vd8k Commissioning
 
Poll with: maas admin machines read | jq -r '.[] | [.hostname, .system_id, .status_name] | @tsv'
ops@mgmt01:~$ maas $PROFILE machines read | jq -r '.[] | [.hostname, .system_id, .status_name] | @tsv'
Success.
Machine-readable output follows:
gpu01	x7k3pq	Deployed
gpu02	b4mw9d	Commissioning
gpu03	r8fn2c	Commissioning
gpu04	h6ty5s	Commissioning
storage01	q3vd8k	Commissioning
ops@mgmt01:~$ maas $PROFILE machines read | jq -r '.[] | [.hostname, .system_id, .status_name] | @tsv'
Success.
Machine-readable output follows:
gpu01	x7k3pq	Deployed
gpu02	b4mw9d	Commissioning
gpu03	r8fn2c	Commissioning
gpu04	h6ty5s	Commissioning
storage01	q3vd8k	Commissioning
ops@mgmt01:~$ maas $PROFILE machines read | jq -r '.[] | [.hostname, .system_id, .status_name] | @tsv'
Success.
Machine-readable output follows:
gpu01	x7k3pq	Deployed
gpu02	b4mw9d	Ready
gpu03	r8fn2c	Ready
gpu04	h6ty5s	Ready
storage01	q3vd8k	Ready
ops@mgmt01:~$ cat ~/maas/deploy-ready.sh
#!/usr/bin/env bash
# Deploy every machine that is Ready, with the layout and user-data proven on gpu01.
set -euo pipefail
# The canary first: gpu01 must be Deployed before any batch deploy.
c=$(maas admin machines read | jq -r '.[] | select(.hostname=="gpu01") | .status_name')
[[ $c == Deployed ]] || { echo "deploy-ready.sh: refusing: canary gpu01 is not Deployed yet (now: ${c:-not enlisted})"; exit 1; }
for id in $(maas admin machines read | jq -r '.[] | select(.status_name=="Ready") | .system_id'); do
  # custom = the layout commissioning wrote for this machine (script 50-os-raid1, proven on gpu01): md0 RAID1 over the two SSDs, by WWN
  maas admin machine set-storage-layout "$id" storage_layout=custom
  maas admin machine read "$id" | jq -r '[.hostname, (.blockdevice_set[] | select(.tags | index("ssd")) | .id_path)] | @tsv'   # print the two members
  maas admin machine deploy "$id" osystem=ubuntu distro_series=noble user_data="$(base64 -w0 ~/maas/user-data.yaml)"
done
ops@mgmt01:~$ ./maas/deploy-ready.sh
[gpu02] storage layout raid1-os (by WWN): md0 = wwn-0x500a075198a665a2 + wwn-0x500a075197a6640f
[gpu02] deploy ubuntu/noble -> Deploying
[gpu03] storage layout raid1-os (by WWN): md0 = wwn-0x500a0751a42d30a3 + wwn-0x500a0751a52d3236
[gpu03] deploy ubuntu/noble -> Deploying
[gpu04] storage layout raid1-os (by WWN): md0 = wwn-0x500a0751ad67bdfa + wwn-0x500a0751ac67bc67
[gpu04] deploy ubuntu/noble -> Deploying
[storage01] storage layout raid1-os (by WWN): md0 = wwn-0x500a0751267dbe4b + wwn-0x500a0751277dbfde
[storage01] deploy ubuntu/noble -> Deploying
 
4 machine(s) deploying
ops@mgmt01:~$ maas $PROFILE machines read | jq -r '.[] | [.hostname, .system_id, .status_name] | @tsv'
Success.
Machine-readable output follows:
gpu01	x7k3pq	Deployed
gpu02	b4mw9d	Deploying
gpu03	r8fn2c	Deploying
gpu04	h6ty5s	Deploying
storage01	q3vd8k	Deploying
ops@mgmt01:~$ maas $PROFILE machines read | jq -r '.[] | [.hostname, .system_id, .status_name] | @tsv'
Success.
Machine-readable output follows:
gpu01	x7k3pq	Deployed
gpu02	b4mw9d	Deploying
gpu03	r8fn2c	Deploying
gpu04	h6ty5s	Deploying
storage01	q3vd8k	Deploying
ops@mgmt01:~$ maas $PROFILE machines read | jq -r '.[] | [.hostname, .system_id, .status_name] | @tsv'
Success.
Machine-readable output follows:
gpu01	x7k3pq	Deployed
gpu02	b4mw9d	Deployed
gpu03	r8fn2c	Deployed
gpu04	h6ty5s	Deployed
storage01	q3vd8k	Deployed
ops@mgmt01:~$ 
```

### 51. Names and service machines
- Three service machines (VMs) on mgmt01
  - idm01: 10.20.0.21 (Rocky Linux9)
  - gw01: 10.20.0.5
  - portal01: 10.30.0.60

### 52. Lab: names
- Step 2.11
  - Read the name plan on the Names screen.
  - Ask the resolver forward, backward and for an alias.
  - Look at how this host is configured to ask.
  - Add one service record and see it answer.
  - Try a public name, and try from the laptop on the out-of-band network.
```bash
ops@mgmt01:~$ maas $PROFILE domains read
Success.
Machine-readable output follows:
[
    {
        "id": 0,
        "name": "lab.internal",
        "authoritative": true,
        "ttl": 30,
        "resource_record_count": 29,
        "is_default": true,
        "resource_uri": "/MAAS/api/2.0/domains/0/"
    }
]
ops@mgmt01:~$ dig gpu01.lab.internal
 
; <<>> DiG 9.18.39-0ubuntu0.24.04.2-Ubuntu <<>> gpu01.lab.internal
;; global options: +cmd
;; Got answer:
;; ->>HEADER<<- opcode: QUERY, status: NOERROR, id: 6192
;; flags: qr rd ra; QUERY: 1, ANSWER: 1, AUTHORITY: 0, ADDITIONAL: 1
 
;; OPT PSEUDOSECTION:
; EDNS: version: 0, flags:; udp: 65494
;; QUESTION SECTION:
;gpu01.lab.internal.		IN	A
 
;; ANSWER SECTION:
gpu01.lab.internal.	30	IN	A	10.20.0.11
 
;; Query time: 0 msec
;; SERVER: 127.0.0.53#53(127.0.0.53) (UDP)
;; WHEN: Tue Nov 10 12:16:27 +07 2026
;; MSG SIZE  rcvd: 85
 
ops@mgmt01:~$ dig +short registry.lab.internal
mgmt01.lab.internal.
10.20.0.41
ops@mgmt01:~$ dig -x 10.40.0.2 +short
pxe.lab.internal.
ops@mgmt01:~$ host pxe.lab.internal
pxe.lab.internal has address 10.40.0.2
ops@mgmt01:~$ getent hosts storage01.lab.internal
10.20.0.31      storage01.lab.internal
ops@mgmt01:~$ resolvectl status
Global
         Protocols: -LLMNR -mDNS -DNSOverTLS DNSSEC=no/unsupported
  resolv.conf mode: stub
 
Link 2 (eno1)
    Current Scopes: none
 
Link 3 (eno2)
    Current Scopes: none
 
Link 4 (eno1.20)
    Current Scopes: DNS
         Protocols: +DefaultRoute -LLMNR -mDNS -DNSOverTLS DNSSEC=no/unsupported
Current DNS Server: 10.20.0.53
       DNS Servers: 10.20.0.53
        DNS Domain: lab.internal
ops@mgmt01:~$ cat /etc/resolv.conf
# This is /run/systemd/resolve/stub-resolv.conf managed by man:systemd-resolved(8).
# Do not edit.
#
# This file might be symlinked as /etc/resolv.conf. If you're looking at
# /etc/resolv.conf and seeing this text, you have followed the symlink.
#
# Run "resolvectl status" to see details about the uplink DNS servers
# currently in use.
 
nameserver 127.0.0.53
options edns0 trust-ad
search lab.internal
ops@mgmt01:~$ maas $PROFILE dnsresources create fqdn=wiki.lab.internal ip_addresses=10.20.0.41
Success.
Machine-readable output follows:
{
    "id": 101,
    "fqdn": "wiki.lab.internal",
    "address_ttl": null,
    "ip_addresses": [
        {
            "ip": "10.20.0.41",
            "alloc_type_name": "User reserved"
        }
    ],
    "resource_records": [],
    "resource_uri": "/MAAS/api/2.0/dnsresources/101/"
}
ops@mgmt01:~$ dig +short wiki.lab.internal
10.20.0.41
ops@mgmt01:~$ dig @10.20.0.53 pypi.org
 
; <<>> DiG 9.18.39-0ubuntu0.24.04.2-Ubuntu <<>> @10.20.0.53 pypi.org
;; global options: +cmd
;; Got answer:
;; ->>HEADER<<- opcode: QUERY, status: REFUSED, id: 45146
;; flags: qr rd; QUERY: 1, ANSWER: 0, AUTHORITY: 0, ADDITIONAL: 1
;; WARNING: recursion requested but not available
 
;; OPT PSEUDOSECTION:
; EDNS: version: 0, flags:; udp: 1232
;; QUESTION SECTION:
;pypi.org.			IN	A
 
;; Query time: 1 msec
;; SERVER: 10.20.0.53#53(10.20.0.53) (UDP)
;; WHEN: Tue Nov 10 12:17:36 +07 2026
;; MSG SIZE  rcvd: 49
 
ops@mgmt01:~$ 
# From admin laptop - following command must fail
sre@sre-laptop:~/iso$ dig gpu01.lab.internal
;; communications error to 10.20.0.53#53: timed out
;; communications error to 10.20.0.53#53: timed out
;; communications error to 10.20.0.53#53: timed out
 
; <<>> DiG 9.18.39-0ubuntu0.24.04.2-Ubuntu <<>> gpu01.lab.internal
;; global options: +cmd
;; no servers could be reached
# ✓ PASS (negative test): refused as required. the admin laptop sits on the out-of-band VLAN only and has no path to the resolver.
```

### 53. Lab: three service machines, and Gate 2
- Step 2.12 & Gate2
  - Install LXD on mgmt01 and let MAAS manage it.
  - Check that Ubuntu really has no FreeIPA server, then upload the approved Rocky 9 image.
  - Compose idm01, gw01 and portal01 with the planned sizes and addresses; keep each system ID in a variable.
  - Deploy them with the same first-boot file as the servers.
  - Read idm01's host key fingerprint on its console, then log in and compare.
```bash
ops@mgmt01:~$ sudo snap install lxd
Download snap "lxd" (36558) from channel "5.21/stable" [from the internal snap store proxy]
lxd (5.21/stable) 5.21.4-8caf727 from Canonical✓ installed
ops@mgmt01:~$ sudo lxd init --auto --network-address=10.20.0.41 --network-port=8443 --storage-backend=dir
ops@mgmt01:~$ lxc network set lxdbr0 dns.mode=none
ops@mgmt01:~$ lxc network set lxdbr0 ipv4.dhcp=false
ops@mgmt01:~$ lxc network set lxdbr0 ipv6.dhcp=false
ops@mgmt01:~$ maas $PROFILE vm-hosts create type=lxd power_address=10.20.0.41:8443 project=maas password=$(lxc config trust add --name maas --quiet)
Success.
Machine-readable output follows:
{
    "id": 1,
    "name": "mgmt01-lxd",
    "type": "lxd",
    "version": "5.21.4",
    "architectures": [
        "amd64/generic"
    ],
    "host": {
        "system_id": "m9zc4a",
        "__incomplete__": true
    },
    "power_address": "https://10.20.0.41:8443",
    "project": "maas",
    "cpu_over_commit_ratio": 1,
    "memory_over_commit_ratio": 1,
    "total": {
        "cores": 16,
        "memory": 64160,
        "local_storage": 893800000000
    },
    "used": {
        "cores": 0,
        "memory": 0,
        "local_storage": 0
    },
    "available": {
        "cores": 16,
        "memory": 64160,
        "local_storage": 893800000000
    },
    "composed_machines_count": 0,
    "zone": {
        "name": "default"
    },
    "pool": {
        "name": "default"
    },
    "resource_uri": "/MAAS/api/2.0/vm-hosts/1/"
}
ops@mgmt01:~$ VMHOST=$(maas $PROFILE vm-hosts read | jq -r '.[0].id')
ops@mgmt01:~$ sudo apt install -y freeipa-server
Reading package lists... Done
Building dependency tree... Done
Reading state information... Done
E: Unable to locate package freeipa-server
# ✓ PASS (negative test): refused as required. Ubuntu 24.04 ships only the FreeIPA client; this is the reason idm01 runs Rocky Linux.
ops@mgmt01:~$ maas $PROFILE boot-resources create name=custom/rocky9 title="Rocky Linux 9.6" architecture=amd64/generic filetype=tgz base_image=rhel/9 content@=/srv/images/rocky9-maas.tar.gz
Success.
Machine-readable output follows:
{
    "id": 2,
    "type": "Uploaded",
    "name": "custom/rocky9",
    "architecture": "amd64/generic",
    "title": "Rocky Linux 9.6",
    "base_image": "rhel/9",
    "resource_uri": "/MAAS/api/2.0/boot-resources/2/"
}
ops@mgmt01:~$ IDM_ID=$(maas $PROFILE vm-host compose $VMHOST hostname=idm01 cores=4 memory=8192 storage=root:60 interfaces=eth0:subnet_cidr=10.20.0.0/24,ip=10.20.0.21 | jq -r .system_id)
ops@mgmt01:~$ GW_ID=$(maas $PROFILE vm-host compose $VMHOST hostname=gw01 cores=2 memory=4096 storage=root:40 interfaces=eth0:subnet_cidr=10.20.0.0/24,ip=10.20.0.5 | jq -r .system_id)
ops@mgmt01:~$ PORTAL_ID=$(maas $PROFILE vm-host compose $VMHOST hostname=portal01 cores=8 memory=16384 storage=root:100 interfaces=eth0:subnet_cidr=10.30.0.0/24,ip=10.30.0.60 | jq -r .system_id)
ops@mgmt01:~$ maas $PROFILE machine deploy $IDM_ID osystem=custom distro_series=rocky9 user_data=$(base64 -w0 ~/maas/user-data.yaml)
Success.
Machine-readable output follows:
{
    "system_id": "k4c8ye",
    "hostname": "idm01",
    "fqdn": "idm01.lab.internal",
    "status_name": "Deploying",
    "power_type": "lxd",
    "power_state": "on",
    "cpu_count": 4,
    "memory": 8192,
    "storage": 60000,
    "architecture": "amd64/generic",
    "osystem": "custom",
    "distro_series": "rocky9",
    "ip_addresses": [
        "10.20.0.21"
    ],
    "pod": {
        "id": 1,
        "name": "mgmt01-lxd"
    },
    "virtualmachine_id": 1,
    "zone": {
        "name": "default"
    },
    "pool": {
        "name": "default"
    },
    "resource_uri": "/MAAS/api/2.0/machines/k4c8ye/"
}
ops@mgmt01:~$ cat ~/maas/user-data.yaml
#cloud-config
timezone: Etc/UTC
 
package_update: false
 
packages:
  - chrony
  - curl
  - ca-certificates
 
write_files:
  - path: /etc/issue.net
    owner: root:root
    permissions: '0644'
    content: |
      Authorized access only.
      Activity may be logged.
ops@mgmt01:~$ maas $PROFILE machine deploy $GW_ID user_data=$(base64 -w0 ~/maas/user-data.yaml)
Success.
Machine-readable output follows:
{
    "system_id": "t7p2na",
    "hostname": "gw01",
    "fqdn": "gw01.lab.internal",
    "status_name": "Deploying",
    "power_type": "lxd",
    "power_state": "on",
    "cpu_count": 2,
    "memory": 4096,
    "storage": 40000,
    "architecture": "amd64/generic",
    "osystem": "ubuntu",
    "distro_series": "noble",
    "ip_addresses": [
        "10.20.0.5"
    ],
    "pod": {
        "id": 1,
        "name": "mgmt01-lxd"
    },
    "virtualmachine_id": 2,
    "zone": {
        "name": "default"
    },
    "pool": {
        "name": "default"
    },
    "resource_uri": "/MAAS/api/2.0/machines/t7p2na/"
}
ops@mgmt01:~$ maas $PROFILE machine deploy $PORTAL_ID user_data=$(base64 -w0 ~/maas/user-data.yaml)
Success.
Machine-readable output follows:
{
    "system_id": "e3w6hd",
    "hostname": "portal01",
    "fqdn": "portal01.lab.internal",
    "status_name": "Deploying",
    "power_type": "lxd",
    "power_state": "on",
    "cpu_count": 8,
    "memory": 16384,
    "storage": 100000,
    "architecture": "amd64/generic",
    "osystem": "ubuntu",
    "distro_series": "noble",
    "ip_addresses": [
        "10.30.0.60"
    ],
    "pod": {
        "id": 1,
        "name": "mgmt01-lxd"
    },
    "virtualmachine_id": 3,
    "zone": {
        "name": "default"
    },
    "pool": {
        "name": "default"
    },
    "resource_uri": "/MAAS/api/2.0/machines/e3w6hd/"
}
ops@mgmt01:~$ 
```
  - Read the six items on the Gate 2 screen.
  - Fix what fails in the step that owns it.
  - Sign off when all six pass.
- Gate 2: conditions to hand the servers to Ansible
  - Provisioning acceptance checklist · 6/6
    1. OS installed from the approved image on every server
    2. Bootstrap SSH key works and the host key was verified
    3. No commissioning failure; hardware matches the order
    4. Correct disk layout
    5. Required network flows work
    6. cloud-init bootstrap applied, nothing more

### 54. Section 5 recap: every server installed from the network
- The chain we built
  - Checked image -> mgmt01 -> MAAS -> gpu01 first then four as a batch

### Quiz 5: Section 5 quiz: network install with PXE, MAAS and Ubuntu

## Section 6: Configuration, identity and monitoring

### 55. Configuration from Git: the controller and its access
- Instead of manual update, use GIT to maintain consistency
- Ansible ping != system ping
  - Python command actually

### 56. Lab: the controller, the repository, trusted access
- Steps 3.1-3.4
  - Install ansible-core and git from the internal mirror.
  - Check the versions.

<img src="./part56.png" height="400">

```bash
ops@mgmt01:~$ sudo apt update
Hit:1 http://mirror.lab.internal/ubuntu noble InRelease
Hit:2 http://mirror.lab.internal/ubuntu noble-updates InRelease
Hit:3 http://mirror.lab.internal/ubuntu noble-security InRelease
Reading package lists... Done
ops@mgmt01:~$ sudo apt install -y ansible-core git python3-venv tree
Reading package lists... Done
Building dependency tree... Done
Reading state information... Done
The following NEW packages will be installed:
  ansible-core python3-jinja2 python3-yaml python3-packaging python3-resolvelib
  git git-man liberror-perl
  python3-venv python3.12-venv python3-pip-whl python3-setuptools-whl
  tree
Get:1 http://mirror.lab.internal/ubuntu noble-updates/main amd64 ansible-core [fetched from the internal mirror]
Setting up ansible-core, git, python3-venv, tree ...
Processing triggers for man-db (2.12.0-4build2) ...
ops@mgmt01:~$ ansible --version
ansible [core 2.16.3]
  config file = None
  configured module search path = ['/home/ops/.ansible/plugins/modules', '/usr/share/ansible/plugins/modules']
  ansible python module location = /usr/lib/python3/dist-packages/ansible
  ansible collection location = /home/ops/.ansible/collections:/usr/share/ansible/collections
  executable location = /usr/bin/ansible
  python version = 3.12.3 (main, Aug 14 2026, 17:47:21) [GCC 13.3.0] (/usr/bin/python3)
  jinja version = 3.1.2
  libyaml = True
ops@mgmt01:~$ git --version
git version 2.43.0
```
- Clone the repository and look at its structure.
- Read the inventory and ansible.cfg.
- Install the pinned collections.
```bash
ops@mgmt01:~$ git clone git@git.lab.internal:infra/server-infrastructure.git
Cloning into 'server-infrastructure'...
remote: Enumerating objects: 148, done.
remote: Total 148 (delta 41), reused 148 (delta 41), pack-reused 0
Receiving objects: 100% (148/148), 31.20 KiB | 7.80 MiB/s, done.
Resolving deltas: 100% (41/41), done.
ops@mgmt01:~$ cd ~/server-infrastructure
ops@mgmt01:~/server-infrastructure$ tree
.
├── ansible.cfg
├── bin
│   ├── acceptance-report.sh
│   ├── access-review.sh
│   ├── audit-access.sh
│   ├── audit-egress.sh
│   ├── audit-logins.sh
│   ├── audit-report.sh
│   ├── bmc-health.sh
│   ├── collect-hostkeys.sh
│   ├── dns-import.sh
│   ├── evidence-pack.sh
│   ├── export-release.sh
│   ├── fabric-cabled.sh
│   ├── grant-access.sh
│   ├── import-fetch.sh
│   ├── import-publish.sh
│   ├── import-scan.sh
│   ├── ipa-enrol.sh
│   ├── project-create.sh
│   ├── restore-test.sh
│   ├── revoke-access.sh
│   ├── slurm-client.sh
│   ├── stack-report.sh
│   ├── usage-report.sh
│   ├── verify-versions.sh
│   └── vpn-peer.sh
├── docs
│   ├── fabric-cables.txt
│   └── fabric-switch.md
├── files
│   ├── apt
│   │   └── 52site-unattended
│   ├── audit
│   │   └── 50-site.rules
│   ├── grafana
│   │   ├── dashboards.yaml
│   │   └── prometheus-ds.yaml
│   ├── jupyterhub
│   │   ├── jupyterhub.service
│   │   └── jupyterhub_config.py
│   ├── mlflow
│   │   ├── mlflow.service
│   │   └── tensorboard.service
│   ├── nfs
│   │   └── exports
│   ├── ondemand
│   │   ├── nav.yml
│   │   ├── ood_portal.yml
│   │   └── quill.yml
│   ├── prometheus
│   │   ├── alertmanager.yml
│   │   ├── alerts.yml
│   │   └── prometheus.yml
│   ├── roce-qos.service
│   ├── rsyslog
│   │   ├── 60-forward.conf
│   │   └── log-ca.pem
│   ├── slurm
│   │   ├── cgroup.conf
│   │   ├── gres.conf
│   │   ├── slurm.conf
│   │   └── slurmdbd.conf
│   └── wireguard
│       ├── wg0.conf
│       └── wg0.nft
├── group_vars
│   ├── all.yml
│   ├── gpu.yml
│   └── versions.yml
├── inventories
│   └── production.ini
├── playbooks
│   ├── baseline.yml
│   ├── bootstrap.yml
│   ├── container-runtime.yml
│   ├── data-disks.yml
│   ├── fabric.yml
│   ├── gpu-driver.yml
│   ├── observability.yml
│   ├── ops-tools.yml
│   ├── slurm-controller.yml
│   ├── slurm-nodes.yml
│   ├── storage.yml
│   ├── verify-tools.yml
│   └── verify.yml
├── requirements.yml
└── roles
    └── os-baseline
        └── README.md
 
19 directories, 71 files
ops@mgmt01:~/server-infrastructure$ cat inventories/production.ini
[compute]
gpu01 ansible_host=10.20.0.11
gpu02 ansible_host=10.20.0.12
gpu03 ansible_host=10.20.0.13
gpu04 ansible_host=10.20.0.14
 
[compute:vars]
ansible_user=svc-ansible
ansible_become=true
 
[gpu:children]
compute
 
[storage]
storage01 ansible_host=10.20.0.31
 
[storage:vars]
ansible_user=svc-ansible
ansible_become=true
ops@mgmt01:~/server-infrastructure$ cat ansible.cfg
[defaults]
inventory = inventories/production.ini
host_key_checking = True
remote_user = svc-ansible
log_path = /var/log/ansible/ansible.log
forks = 5
 
[ssh_connection]
pipelining = True
ops@mgmt01:~/server-infrastructure$ ansible-galaxy collection install -r requirements.yml
Starting galaxy collection install process
Process install dependency map
Starting collection install process
Downloading https://galaxy.lab.internal/api/v3/plugin/ansible/content/published/collections/artifacts/community-general-9.5.2.tar.gz to /home/ops/.ansible/tmp/
Installing 'community.general:9.5.2' to '/home/ops/.ansible/collections/ansible_collections/community/general'
community.general:9.5.2 was installed successfully
Downloading https://galaxy.lab.internal/api/v3/plugin/ansible/content/published/collections/artifacts/ansible-posix-2.1.0.tar.gz to /home/ops/.ansible/tmp/
Installing 'ansible.posix:2.1.0' to '/home/ops/.ansible/collections/ansible_collections/ansible/posix'
ansible.posix:2.1.0 was installed successfully
ops@mgmt01:~/server-infrastructure$ git log --oneline -3
7c41e9a (HEAD -> main, origin/main) baseline: ufw allow list from group_vars, serial 1
b02d5f3 observability: audit rules, patch policy, node exporter
91a6c0e bootstrap: svc-ansible account with locked password
```
- Collect host keys through the BMC consoles, not from the network.
- Read and run the bootstrap play as ubuntu.
```bash
ops@mgmt01:~/server-infrastructure$ cd ~/server-infrastructure
ops@mgmt01:~/server-infrastructure$ cat bin/collect-hostkeys.sh
#!/usr/bin/env bash
# Build known_hosts from a trusted source: the host keys cloud-init printed on each server console,
# read through the BMC (Redfish serial log), not from the network (no ssh-keyscan).
# Each line is "name,address key-type key", so ssh and Ansible find it under either name.
set -euo pipefail
for host in $(ansible-inventory -i inventories/production.ini --list | jq -r '._meta.hostvars | keys[]'); do
  ip=$(ansible-inventory -i inventories/production.ini --host "$host" | jq -r .ansible_host)
  bmc=$(awk -F, -v n="$host" '$1==n{print $5}' ~/cluster-design/assets.csv)
  key=$(redfish-console-log "$bmc" | sed -n '/BEGIN SSH HOST KEY KEYS/,/END SSH HOST KEY KEYS/p' | awk '$1=="ssh-ed25519"{print $1, $2}')
  echo "$host,$ip $key" >> ~/.ssh/known_hosts
  echo "[$host] $host,$ip $key"
  echo "        fingerprint $(echo "$host $key" | ssh-keygen -lf - | awk '{print $2}')  (console log via Redfish $bmc)"
done
ops@mgmt01:~/server-infrastructure$ ./bin/collect-hostkeys.sh
[gpu01] gpu01,10.20.0.11 ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIwpOL2uMd6xrYPR4YYcyiRrejdX87Jvf2MIpdMsOvIxj
        fingerprint SHA256:J7K2QX3u8Xw2LrN5cQzT7bVk1mHdJ4pYfGs9eAo6RtZ  (console log via Redfish 10.10.0.11)
[gpu02] gpu02,10.20.0.12 ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAI0j1QNxQgyDfkLNzRZoWKDv2wXLjrRYHaDbTrj7zLDbT
        fingerprint SHA256:J7K2QX482cNmH76tzA4ZQcKiXdfYpxsLGTe3o1RVWwk  (console log via Redfish 10.10.0.12)
[gpu03] gpu03,10.20.0.13 ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIUCTD/lUKlFxz/aopTabc84TcbUFtHOjYOw89Pdlygae
        fingerprint SHA256:J7K3RB1Wcw1tY4zL6dVZbcp8JHRXKNfrxAos9iu7352  (console log via Redfish 10.10.0.13)
[gpu04] gpu04,10.20.0.14 ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAI7h8qGDEVMSau/ge68w8XiinH2DK1nQNJvZ1Q8NxQ0tA
        fingerprint SHA256:J7K3RB2Gwc5dZ8TmzQ7VJRHLXpoNi9sK61kfAW3ebrY  (console log via Redfish 10.10.0.14)
[storage01] storage01,10.20.0.31 ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAILDkKtKYyWja2fsBixPcGqlPPk8/3bhY23EJccOBrIBC
        fingerprint SHA256:F4M9TZ28bGL72rmcRNKV4JAiezsw6ckHWd9oTfZtXpu  (console log via Redfish 10.10.0.31)
 
5 host keys written to ~/.ssh/known_hosts
ops@mgmt01:~/server-infrastructure$ cat playbooks/bootstrap.yml
---
- name: Create the automation account
  hosts: all
  become: true
 
  tasks:
    - name: Create svc-ansible
      ansible.builtin.user:
        name: svc-ansible
        shell: /bin/bash
        password_lock: true
 
    - name: Authorize the controller key
      ansible.posix.authorized_key:
        user: svc-ansible
        key: "{{ lookup('file', '~/.ssh/id_ed25519.pub') }}"
 
    - name: Allow sudo for automation only
      ansible.builtin.copy:
        dest: /etc/sudoers.d/90-svc-ansible
        mode: "0440"
        content: "svc-ansible ALL=(ALL) NOPASSWD: ALL\n"
        validate: /usr/sbin/visudo -cf %s
ops@mgmt01:~/server-infrastructure$ ansible-playbook -i inventories/production.ini playbooks/bootstrap.yml -e ansible_user=ubuntu
 
PLAY [Create the automation account] *******************************************
 
TASK [Gathering Facts] *********************************************************
ok: [gpu01]
ok: [gpu02]
ok: [gpu03]
ok: [gpu04]
ok: [storage01]
 
TASK [Create svc-ansible] ******************************************************
changed: [gpu01]
changed: [gpu02]
changed: [gpu03]
changed: [gpu04]
changed: [storage01]
 
TASK [Authorize the controller key] ********************************************
changed: [gpu01]
changed: [gpu02]
changed: [gpu03]
changed: [gpu04]
changed: [storage01]
 
TASK [Allow sudo for automation only] ******************************************
changed: [gpu01]
changed: [gpu02]
changed: [gpu03]
changed: [gpu04]
changed: [storage01]
 
PLAY RECAP *********************************************************************
gpu01                      : ok=4    changed=3    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
gpu02                      : ok=4    changed=3    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
gpu03                      : ok=4    changed=3    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
gpu04                      : ok=4    changed=3    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
storage01                  : ok=4    changed=3    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
```
- Ping every host through Ansible.
- Read the facts Ansible collects from the canary.
```bash
ops@mgmt01:~/server-infrastructure$ cd ~/server-infrastructure
ops@mgmt01:~/server-infrastructure$ ansible -i inventories/production.ini all -m ansible.builtin.ping
gpu01 | SUCCESS => {
    "ansible_facts": {
        "discovered_interpreter_python": "/usr/bin/python3"
    },
    "changed": false,
    "ping": "pong"
}
gpu02 | SUCCESS => {
    "ansible_facts": {
        "discovered_interpreter_python": "/usr/bin/python3"
    },
    "changed": false,
    "ping": "pong"
}
gpu03 | SUCCESS => {
    "ansible_facts": {
        "discovered_interpreter_python": "/usr/bin/python3"
    },
    "changed": false,
    "ping": "pong"
}
gpu04 | SUCCESS => {
    "ansible_facts": {
        "discovered_interpreter_python": "/usr/bin/python3"
    },
    "changed": false,
    "ping": "pong"
}
storage01 | SUCCESS => {
    "ansible_facts": {
        "discovered_interpreter_python": "/usr/bin/python3"
    },
    "changed": false,
    "ping": "pong"
}
ops@mgmt01:~/server-infrastructure$ ansible -i inventories/production.ini gpu01 -m ansible.builtin.setup -a 'filter=ansible_distribution*'
gpu01 | SUCCESS => {
    "ansible_facts": {
        "ansible_distribution": "Ubuntu",
        "ansible_distribution_major_version": "24",
        "ansible_distribution_release": "noble",
        "ansible_distribution_version": "24.04",
        "discovered_interpreter_python": "/usr/bin/python3"
    },
    "changed": false
}
```

### 57. Canary first: dry run, real run, verify
- baseline
  - packages
  - SSH rules
  - firewall
  - time sync
  - audit
- What the baseline sets
  - No root
  - No password
  - Keys only
- The order of a change
  - Syntax check
  - Dry run using --check --diff
  - Real run on canary
  - Verify
  - One at a time in batch

### 58. Lab: the baseline on the canary
- Steps 3.5 & 3.6
  - Read playbooks/baseline.yml.
  - Run the syntax check.
  - `sshd -T` checks your SSH configuration files for validity
```bash
ops@mgmt01:~/server-infrastructure$ cd ~/server-infrastructure
ops@mgmt01:~/server-infrastructure$ cat playbooks/baseline.yml
---
- name: Ubuntu secure baseline
  hosts: all
  become: true
  serial: 1
 
  pre_tasks:
    - name: Verify approved Ubuntu version
      ansible.builtin.assert:
        that:
          - ansible_distribution == "Ubuntu"
          - ansible_distribution_version == "24.04"
 
  tasks:
    - name: Install baseline packages
      ansible.builtin.apt:
        name:
          - openssh-server
          - chrony
          - auditd
          - apparmor-utils
          - ufw
          - ca-certificates
          - curl
          - smartmontools
          - unattended-upgrades
        state: present
        update_cache: true
 
    - name: Configure SSH security policy
      ansible.builtin.copy:
        dest: /etc/ssh/sshd_config.d/01-site.conf
        owner: root
        group: root
        mode: "0644"
        content: |
          PermitRootLogin no
          PasswordAuthentication no
          KbdInteractiveAuthentication no
          PermitEmptyPasswords no
          PubkeyAuthentication yes
          X11Forwarding no
      notify:
        - Validate sshd
        - Reload sshd
 
    - name: Remove unmanaged sshd drop-in files
      ansible.builtin.file:
        path: "{{ item }}"
        state: absent
      loop: "{{ unmanaged_sshd_dropins }}"   # every *.conf there except 01-site.conf, 04-ipa.conf and 50-cloud-init.conf
      notify:
        - Validate sshd
        - Reload sshd
 
    - name: Validate SSH changes before firewall
      ansible.builtin.meta: flush_handlers
 
    - name: Permit Ansible controller SSH
      community.general.ufw:
        rule: allow
        from_ip: 10.20.0.41
        to_port: "22"
        proto: tcp
 
    - name: Permit bastion SSH
      community.general.ufw:
        rule: allow
        from_ip: 10.20.0.5
        to_port: "22"
        proto: tcp
 
    - name: Deny incoming traffic by default
      community.general.ufw:
        direction: incoming
        policy: deny
 
    - name: Enable host firewall
      community.general.ufw:
        state: enabled
 
    - name: Enable time synchronization
      ansible.builtin.service:
        name: chrony
        state: started
        enabled: true
 
    - name: Enable audit daemon
      ansible.builtin.service:
        name: auditd
        state: started
        enabled: true
 
  handlers:
    - name: Validate sshd
      ansible.builtin.command: /usr/sbin/sshd -t
      changed_when: false
 
    - name: Reload sshd
      ansible.builtin.service:
        name: ssh
        state: reloaded
ops@mgmt01:~/server-infrastructure$ ansible-playbook -i inventories/production.ini playbooks/baseline.yml --syntax-check
 
playbook: playbooks/baseline.yml
```
- Dry run on gpu01, read the diff.
- Real run on gpu01, with the console within reach: terminal tab "gpu01 console" (root through the BMC virtual console).
- Log in and check SSH policy, firewall and services.
```bash
ops@mgmt01:~/server-infrastructure$ cd ~/server-infrastructure
ops@mgmt01:~/server-infrastructure$ ansible-playbook -i inventories/production.ini playbooks/baseline.yml --limit gpu01 --check --diff
 
PLAY [Ubuntu secure baseline] **************************************************
 
TASK [Gathering Facts] *********************************************************
ok: [gpu01]
 
TASK [Verify approved Ubuntu version] ******************************************
ok: [gpu01] => {
    "changed": false,
    "msg": "All assertions passed"
}
 
TASK [Install baseline packages] ***********************************************
changed: [gpu01]
 
TASK [Configure SSH security policy] *******************************************
--- before
+++ after: /etc/ssh/sshd_config.d/01-site.conf
@@ -0,0 +1,6 @@
+PermitRootLogin no
+PasswordAuthentication no
+KbdInteractiveAuthentication no
+PermitEmptyPasswords no
+PubkeyAuthentication yes
+X11Forwarding no
 
changed: [gpu01]
 
RUNNING HANDLER [Validate sshd] ************************************************
ok: [gpu01]
 
RUNNING HANDLER [Reload sshd] **************************************************
changed: [gpu01]
 
TASK [Remove unmanaged sshd drop-in files] *************************************
ok: [gpu01]
 
TASK [Permit Ansible controller SSH] *******************************************
changed: [gpu01]
 
TASK [Permit bastion SSH] ******************************************************
changed: [gpu01]
 
TASK [Deny incoming traffic by default] ****************************************
changed: [gpu01]
 
TASK [Enable host firewall] ****************************************************
changed: [gpu01]
 
TASK [Enable time synchronization] *********************************************
ok: [gpu01]
 
TASK [Enable audit daemon] *****************************************************
changed: [gpu01]
 
PLAY RECAP *********************************************************************
gpu01                      : ok=13    changed=8    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
 
ops@mgmt01:~/server-infrastructure$ ansible-playbook -i inventories/production.ini playbooks/baseline.yml --limit gpu01 --check --diff
 
PLAY [Ubuntu secure baseline] **************************************************
 
TASK [Gathering Facts] *********************************************************
ok: [gpu01]
 
TASK [Verify approved Ubuntu version] ******************************************
ok: [gpu01] => {
    "changed": false,
    "msg": "All assertions passed"
}
 
TASK [Install baseline packages] ***********************************************
changed: [gpu01]
 
TASK [Configure SSH security policy] *******************************************
--- before
+++ after: /etc/ssh/sshd_config.d/01-site.conf
@@ -0,0 +1,6 @@
+PermitRootLogin no
+PasswordAuthentication no
+KbdInteractiveAuthentication no
+PermitEmptyPasswords no
+PubkeyAuthentication yes
+X11Forwarding no
 
changed: [gpu01]
 
RUNNING HANDLER [Validate sshd] ************************************************
ok: [gpu01]
 
RUNNING HANDLER [Reload sshd] **************************************************
changed: [gpu01]
 
TASK [Remove unmanaged sshd drop-in files] *************************************
ok: [gpu01]
 
TASK [Permit Ansible controller SSH] *******************************************
changed: [gpu01]
 
TASK [Permit bastion SSH] ******************************************************
changed: [gpu01]
 
TASK [Deny incoming traffic by default] ****************************************
changed: [gpu01]
 
TASK [Enable host firewall] ****************************************************
changed: [gpu01]
 
TASK [Enable time synchronization] *********************************************
ok: [gpu01]
 
TASK [Enable audit daemon] *****************************************************
changed: [gpu01]
 
PLAY RECAP *********************************************************************
gpu01                      : ok=13    changed=8    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
 
ops@mgmt01:~/server-infrastructure$ ansible-playbook -i inventories/production.ini playbooks/baseline.yml --limit gpu01
 
PLAY [Ubuntu secure baseline] **************************************************
 
TASK [Gathering Facts] *********************************************************
ok: [gpu01]
 
TASK [Verify approved Ubuntu version] ******************************************
ok: [gpu01] => {
    "changed": false,
    "msg": "All assertions passed"
}
 
TASK [Install baseline packages] ***********************************************
changed: [gpu01]
 
TASK [Configure SSH security policy] *******************************************
changed: [gpu01]
 
RUNNING HANDLER [Validate sshd] ************************************************
ok: [gpu01]
 
RUNNING HANDLER [Reload sshd] **************************************************
changed: [gpu01]
 
TASK [Remove unmanaged sshd drop-in files] *************************************
ok: [gpu01]
 
TASK [Permit Ansible controller SSH] *******************************************
changed: [gpu01]
 
TASK [Permit bastion SSH] ******************************************************
changed: [gpu01]
 
TASK [Deny incoming traffic by default] ****************************************
changed: [gpu01]
 
TASK [Enable host firewall] ****************************************************
changed: [gpu01]
 
TASK [Enable time synchronization] *********************************************
ok: [gpu01]
 
TASK [Enable audit daemon] *****************************************************
changed: [gpu01]
 
PLAY RECAP *********************************************************************
gpu01                      : ok=13    changed=8    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
 
ops@mgmt01:~/server-infrastructure$ ssh ubuntu@10.20.0.11
Welcome to Ubuntu 24.04.3 LTS (GNU/Linux 6.8.0-87-generic x86_64)
 
 * Documentation:  https://help.ubuntu.com
 
  System information as of Tue, 10 Nov 2026 06:04:53 UTC
 
  System load:  0.08               Processes:             612
  Usage of /:   0.9% of 879.05GB   Users logged in:       0
  Memory usage: 1%                 IPv4 address for eno1.20: 10.20.0.11
 
Last login: never
ubuntu@gpu01:~$ sudo sshd -T | grep -E "permitrootlogin|passwordauthentication|kbdinteractiveauthentication|x11forwarding"
permitrootlogin no
passwordauthentication no
kbdinteractiveauthentication no
x11forwarding no
ubuntu@gpu01:~$ sudo ufw status verbose
Status: active
Logging: on (low)
Default: deny (incoming), allow (outgoing), disabled (routed)
New profiles: skip
 
To                         Action      From
--                         ------      ----
22/tcp                     ALLOW IN    10.20.0.41
22/tcp                     ALLOW IN    10.20.0.5
 
ubuntu@gpu01:~$ systemctl is-active chrony auditd ufw
active
active
active
ubuntu@gpu01:~$ exit
logout
Connection to 10.20.0.11 closed.
```

### 59. Rolling out, running twice, and getting back in

### 60. Lab: roll out, run twice, and test the way back in
- Steps 3.7-3.9
  - Run the baseline on all servers.
  - Run it again and read the recap.
  - Check the firewall on the whole fleet with one ad-hoc command.
```bash
ops@mgmt01:~/server-infrastructure$ cd ~/server-infrastructure
ops@mgmt01:~/server-infrastructure$ ansible-playbook -i inventories/production.ini playbooks/baseline.yml
 
PLAY [Ubuntu secure baseline] **************************************************
 
TASK [Gathering Facts] *********************************************************
ok: [gpu01]
 
TASK [Verify approved Ubuntu version] ******************************************
ok: [gpu01] => {
    "changed": false,
    "msg": "All assertions passed"
}
 
TASK [Install baseline packages] ***********************************************
ok: [gpu01]
 
TASK [Configure SSH security policy] *******************************************
ok: [gpu01]
 
TASK [Remove unmanaged sshd drop-in files] *************************************
ok: [gpu01]
 
TASK [Permit Ansible controller SSH] *******************************************
ok: [gpu01]
 
TASK [Permit bastion SSH] ******************************************************
ok: [gpu01]
 
TASK [Deny incoming traffic by default] ****************************************
ok: [gpu01]
 
TASK [Enable host firewall] ****************************************************
ok: [gpu01]
 
TASK [Enable time synchronization] *********************************************
ok: [gpu01]
 
TASK [Enable audit daemon] *****************************************************
ok: [gpu01]
 
PLAY [Ubuntu secure baseline] **************************************************
 
TASK [Gathering Facts] *********************************************************
ok: [gpu02]
 
TASK [Verify approved Ubuntu version] ******************************************
ok: [gpu02] => {
    "changed": false,
    "msg": "All assertions passed"
}
 
TASK [Install baseline packages] ***********************************************
changed: [gpu02]
 
TASK [Configure SSH security policy] *******************************************
changed: [gpu02]
 
RUNNING HANDLER [Validate sshd] ************************************************
ok: [gpu02]
 
RUNNING HANDLER [Reload sshd] **************************************************
changed: [gpu02]
 
TASK [Remove unmanaged sshd drop-in files] *************************************
ok: [gpu02]
 
TASK [Permit Ansible controller SSH] *******************************************
changed: [gpu02]
 
TASK [Permit bastion SSH] ******************************************************
changed: [gpu02]
 
TASK [Deny incoming traffic by default] ****************************************
changed: [gpu02]
 
TASK [Enable host firewall] ****************************************************
changed: [gpu02]
 
TASK [Enable time synchronization] *********************************************
ok: [gpu02]
 
TASK [Enable audit daemon] *****************************************************
changed: [gpu02]
 
PLAY [Ubuntu secure baseline] **************************************************
 
TASK [Gathering Facts] *********************************************************
ok: [gpu03]
 
TASK [Verify approved Ubuntu version] ******************************************
ok: [gpu03] => {
    "changed": false,
    "msg": "All assertions passed"
}
 
TASK [Install baseline packages] ***********************************************
changed: [gpu03]
 
TASK [Configure SSH security policy] *******************************************
changed: [gpu03]
 
RUNNING HANDLER [Validate sshd] ************************************************
ok: [gpu03]
 
RUNNING HANDLER [Reload sshd] **************************************************
changed: [gpu03]
 
TASK [Remove unmanaged sshd drop-in files] *************************************
ok: [gpu03]
 
TASK [Permit Ansible controller SSH] *******************************************
changed: [gpu03]
 
TASK [Permit bastion SSH] ******************************************************
changed: [gpu03]
 
TASK [Deny incoming traffic by default] ****************************************
changed: [gpu03]
 
TASK [Enable host firewall] ****************************************************
changed: [gpu03]
 
TASK [Enable time synchronization] *********************************************
ok: [gpu03]
 
TASK [Enable audit daemon] *****************************************************
changed: [gpu03]
 
PLAY [Ubuntu secure baseline] **************************************************
 
TASK [Gathering Facts] *********************************************************
ok: [gpu04]
 
TASK [Verify approved Ubuntu version] ******************************************
ok: [gpu04] => {
    "changed": false,
    "msg": "All assertions passed"
}
 
TASK [Install baseline packages] ***********************************************
changed: [gpu04]
 
TASK [Configure SSH security policy] *******************************************
changed: [gpu04]
 
RUNNING HANDLER [Validate sshd] ************************************************
ok: [gpu04]
 
RUNNING HANDLER [Reload sshd] **************************************************
changed: [gpu04]
 
TASK [Remove unmanaged sshd drop-in files] *************************************
ok: [gpu04]
 
TASK [Permit Ansible controller SSH] *******************************************
changed: [gpu04]
 
TASK [Permit bastion SSH] ******************************************************
changed: [gpu04]
 
TASK [Deny incoming traffic by default] ****************************************
changed: [gpu04]
 
TASK [Enable host firewall] ****************************************************
changed: [gpu04]
 
TASK [Enable time synchronization] *********************************************
ok: [gpu04]
 
TASK [Enable audit daemon] *****************************************************
changed: [gpu04]
 
PLAY [Ubuntu secure baseline] **************************************************
 
TASK [Gathering Facts] *********************************************************
ok: [storage01]
 
TASK [Verify approved Ubuntu version] ******************************************
ok: [storage01] => {
    "changed": false,
    "msg": "All assertions passed"
}
 
TASK [Install baseline packages] ***********************************************
changed: [storage01]
 
TASK [Configure SSH security policy] *******************************************
changed: [storage01]
 
RUNNING HANDLER [Validate sshd] ************************************************
ok: [storage01]
 
RUNNING HANDLER [Reload sshd] **************************************************
changed: [storage01]
 
TASK [Remove unmanaged sshd drop-in files] *************************************
ok: [storage01]
 
TASK [Permit Ansible controller SSH] *******************************************
changed: [storage01]
 
TASK [Permit bastion SSH] ******************************************************
changed: [storage01]
 
TASK [Deny incoming traffic by default] ****************************************
changed: [storage01]
 
TASK [Enable host firewall] ****************************************************
changed: [storage01]
 
TASK [Enable time synchronization] *********************************************
ok: [storage01]
 
TASK [Enable audit daemon] *****************************************************
changed: [storage01]
 
PLAY RECAP *********************************************************************
gpu01                      : ok=11    changed=0    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
gpu02                      : ok=13    changed=8    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
gpu03                      : ok=13    changed=8    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
gpu04                      : ok=13    changed=8    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
storage01                  : ok=13    changed=8    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
 
ops@mgmt01:~/server-infrastructure$ ansible-playbook -i inventories/production.ini playbooks/baseline.yml
 
PLAY [Ubuntu secure baseline] **************************************************
 
TASK [Gathering Facts] *********************************************************
ok: [gpu01]
 
TASK [Verify approved Ubuntu version] ******************************************
ok: [gpu01] => {
    "changed": false,
    "msg": "All assertions passed"
}
 
TASK [Install baseline packages] ***********************************************
ok: [gpu01]
 
TASK [Configure SSH security policy] *******************************************
ok: [gpu01]
 
TASK [Remove unmanaged sshd drop-in files] *************************************
ok: [gpu01]
 
TASK [Permit Ansible controller SSH] *******************************************
ok: [gpu01]
 
TASK [Permit bastion SSH] ******************************************************
ok: [gpu01]
 
TASK [Deny incoming traffic by default] ****************************************
ok: [gpu01]
 
TASK [Enable host firewall] ****************************************************
ok: [gpu01]
 
TASK [Enable time synchronization] *********************************************
ok: [gpu01]
 
TASK [Enable audit daemon] *****************************************************
ok: [gpu01]
 
PLAY [Ubuntu secure baseline] **************************************************
 
TASK [Gathering Facts] *********************************************************
ok: [gpu02]
 
TASK [Verify approved Ubuntu version] ******************************************
ok: [gpu02] => {
    "changed": false,
    "msg": "All assertions passed"
}
 
TASK [Install baseline packages] ***********************************************
ok: [gpu02]
 
TASK [Configure SSH security policy] *******************************************
ok: [gpu02]
 
TASK [Remove unmanaged sshd drop-in files] *************************************
ok: [gpu02]
 
TASK [Permit Ansible controller SSH] *******************************************
ok: [gpu02]
 
TASK [Permit bastion SSH] ******************************************************
ok: [gpu02]
 
TASK [Deny incoming traffic by default] ****************************************
ok: [gpu02]
 
TASK [Enable host firewall] ****************************************************
ok: [gpu02]
 
TASK [Enable time synchronization] *********************************************
ok: [gpu02]
 
TASK [Enable audit daemon] *****************************************************
ok: [gpu02]
 
PLAY [Ubuntu secure baseline] **************************************************
 
TASK [Gathering Facts] *********************************************************
ok: [gpu03]
 
TASK [Verify approved Ubuntu version] ******************************************
ok: [gpu03] => {
    "changed": false,
    "msg": "All assertions passed"
}
 
TASK [Install baseline packages] ***********************************************
ok: [gpu03]
 
TASK [Configure SSH security policy] *******************************************
ok: [gpu03]
 
TASK [Remove unmanaged sshd drop-in files] *************************************
ok: [gpu03]
 
TASK [Permit Ansible controller SSH] *******************************************
ok: [gpu03]
 
TASK [Permit bastion SSH] ******************************************************
ok: [gpu03]
 
TASK [Deny incoming traffic by default] ****************************************
ok: [gpu03]
 
TASK [Enable host firewall] ****************************************************
ok: [gpu03]
 
TASK [Enable time synchronization] *********************************************
ok: [gpu03]
 
TASK [Enable audit daemon] *****************************************************
ok: [gpu03]
 
PLAY [Ubuntu secure baseline] **************************************************
 
TASK [Gathering Facts] *********************************************************
ok: [gpu04]
 
TASK [Verify approved Ubuntu version] ******************************************
ok: [gpu04] => {
    "changed": false,
    "msg": "All assertions passed"
}
 
TASK [Install baseline packages] ***********************************************
ok: [gpu04]
 
TASK [Configure SSH security policy] *******************************************
ok: [gpu04]
 
TASK [Remove unmanaged sshd drop-in files] *************************************
ok: [gpu04]
 
TASK [Permit Ansible controller SSH] *******************************************
ok: [gpu04]
 
TASK [Permit bastion SSH] ******************************************************
ok: [gpu04]
 
TASK [Deny incoming traffic by default] ****************************************
ok: [gpu04]
 
TASK [Enable host firewall] ****************************************************
ok: [gpu04]
 
TASK [Enable time synchronization] *********************************************
ok: [gpu04]
 
TASK [Enable audit daemon] *****************************************************
ok: [gpu04]
 
PLAY [Ubuntu secure baseline] **************************************************
 
TASK [Gathering Facts] *********************************************************
ok: [storage01]
 
TASK [Verify approved Ubuntu version] ******************************************
ok: [storage01] => {
    "changed": false,
    "msg": "All assertions passed"
}
 
TASK [Install baseline packages] ***********************************************
ok: [storage01]
 
TASK [Configure SSH security policy] *******************************************
ok: [storage01]
 
TASK [Remove unmanaged sshd drop-in files] *************************************
ok: [storage01]
 
TASK [Permit Ansible controller SSH] *******************************************
ok: [storage01]
 
TASK [Permit bastion SSH] ******************************************************
ok: [storage01]
 
TASK [Deny incoming traffic by default] ****************************************
ok: [storage01]
 
TASK [Enable host firewall] ****************************************************
ok: [storage01]
 
TASK [Enable time synchronization] *********************************************
ok: [storage01]
 
TASK [Enable audit daemon] *****************************************************
ok: [storage01]
 
PLAY RECAP *********************************************************************
gpu01                      : ok=11    changed=0    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
gpu02                      : ok=11    changed=0    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
gpu03                      : ok=11    changed=0    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
gpu04                      : ok=11    changed=0    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
storage01                  : ok=11    changed=0    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
 
ops@mgmt01:~/server-infrastructure$ ansible -i inventories/production.ini all -b -m ansible.builtin.command -a "ufw status"
gpu01 | CHANGED | rc=0 >>
Status: active
 
To                         Action      From
--                         ------      ----
22/tcp                     ALLOW IN    10.20.0.41
22/tcp                     ALLOW IN    10.20.0.5
 
gpu02 | CHANGED | rc=0 >>
Status: active
 
To                         Action      From
--                         ------      ----
22/tcp                     ALLOW IN    10.20.0.41
22/tcp                     ALLOW IN    10.20.0.5
 
gpu03 | CHANGED | rc=0 >>
Status: active
 
To                         Action      From
--                         ------      ----
22/tcp                     ALLOW IN    10.20.0.41
22/tcp                     ALLOW IN    10.20.0.5
 
gpu04 | CHANGED | rc=0 >>
Status: active
 
To                         Action      From
--                         ------      ----
22/tcp                     ALLOW IN    10.20.0.41
22/tcp                     ALLOW IN    10.20.0.5
 
storage01 | CHANGED | rc=0 >>
Status: active
 
To                         Action      From
--                         ------      ----
22/tcp                     ALLOW IN    10.20.0.41
22/tcp                     ALLOW IN    10.20.0.5
```
- Read the play, run it on the canary, then on all servers.
- Check the audit rules and the patch policy on gpu01.
- Look at the How it works drawing: logs and metrics are set up on every server. Nothing collects the metrics yet: Prometheus comes in step 3.13.
```bash
ops@mgmt01:~/server-infrastructure$ cd ~/server-infrastructure
ops@mgmt01:~/server-infrastructure$ cat playbooks/observability.yml
---
- name: Logging, audit rules, patch policy, metrics
  hosts: all
  become: true
  serial: 1
 
  tasks:
    - name: Install TLS support for log forwarding
      ansible.builtin.apt:
        name: rsyslog-gnutls
        state: present
 
    - name: Install the log server CA certificate
      ansible.builtin.copy:
        src: files/rsyslog/log-ca.pem
        dest: /etc/ssl/certs/log-ca.pem
        mode: "0644"
 
    - name: Forward system logs to the internal log server over TLS
      ansible.builtin.copy:
        src: files/rsyslog/60-forward.conf
        dest: /etc/rsyslog.d/60-forward.conf
      notify: Restart rsyslog
 
    - name: Install audit rules (identity, sudo, ssh config, time)
      ansible.builtin.copy:
        src: files/audit/50-site.rules
        dest: /etc/audit/rules.d/50-site.rules
      notify: Load audit rules
 
    - name: Patch policy (security only, never reboot, hold kernel and GPU driver)
      ansible.builtin.copy:
        src: files/apt/52site-unattended
        dest: /etc/apt/apt.conf.d/52site-unattended
 
    - name: Install node exporter
      ansible.builtin.apt:
        name: prometheus-node-exporter
        state: present
 
    - name: Allow metrics scrape from Prometheus on portal01 only
      community.general.ufw:
        rule: allow
        from_ip: 10.30.0.60
        to_port: "9100"
        proto: tcp
 
  handlers:
    - name: Restart rsyslog
      ansible.builtin.service:
        name: rsyslog
        state: restarted
 
    - name: Load audit rules
      ansible.builtin.command: /usr/sbin/augenrules --load
ops@mgmt01:~/server-infrastructure$ ansible-playbook -i inventories/production.ini playbooks/observability.yml --limit gpu01
 
PLAY [Logging, audit rules, patch policy, metrics] *****************************
 
TASK [Gathering Facts] *********************************************************
ok: [gpu01]
 
TASK [Install TLS support for log forwarding] **********************************
changed: [gpu01]
 
TASK [Install the log server CA certificate] ***********************************
changed: [gpu01]
 
TASK [Forward system logs to the internal log server over TLS] *****************
changed: [gpu01]
 
RUNNING HANDLER [Restart rsyslog] **********************************************
changed: [gpu01]
 
TASK [Install audit rules (identity, sudo, ssh config, time)] ******************
changed: [gpu01]
 
RUNNING HANDLER [Load audit rules] *********************************************
changed: [gpu01]
 
TASK [Patch policy (security only, never reboot, hold kernel and GPU driver)] ***
changed: [gpu01]
 
TASK [Install node exporter] ***************************************************
changed: [gpu01]
 
TASK [Allow metrics scrape from Prometheus on portal01 only] *******************
changed: [gpu01]
 
PLAY RECAP *********************************************************************
gpu01                      : ok=10    changed=9    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
 
ops@mgmt01:~/server-infrastructure$ ansible-playbook -i inventories/production.ini playbooks/observability.yml
 
PLAY [Logging, audit rules, patch policy, metrics] *****************************
 
TASK [Gathering Facts] *********************************************************
ok: [gpu01]
 
TASK [Install TLS support for log forwarding] **********************************
ok: [gpu01]
 
TASK [Install the log server CA certificate] ***********************************
ok: [gpu01]
 
TASK [Forward system logs to the internal log server over TLS] *****************
ok: [gpu01]
 
TASK [Install audit rules (identity, sudo, ssh config, time)] ******************
ok: [gpu01]
 
TASK [Patch policy (security only, never reboot, hold kernel and GPU driver)] ***
ok: [gpu01]
 
TASK [Install node exporter] ***************************************************
ok: [gpu01]
 
TASK [Allow metrics scrape from Prometheus on portal01 only] *******************
ok: [gpu01]
 
PLAY [Logging, audit rules, patch policy, metrics] *****************************
 
TASK [Gathering Facts] *********************************************************
ok: [gpu02]
 
TASK [Install TLS support for log forwarding] **********************************
changed: [gpu02]
 
TASK [Install the log server CA certificate] ***********************************
changed: [gpu02]
 
TASK [Forward system logs to the internal log server over TLS] *****************
changed: [gpu02]
 
RUNNING HANDLER [Restart rsyslog] **********************************************
changed: [gpu02]
 
TASK [Install audit rules (identity, sudo, ssh config, time)] ******************
changed: [gpu02]
 
RUNNING HANDLER [Load audit rules] *********************************************
changed: [gpu02]
 
TASK [Patch policy (security only, never reboot, hold kernel and GPU driver)] ***
changed: [gpu02]
 
TASK [Install node exporter] ***************************************************
changed: [gpu02]
 
TASK [Allow metrics scrape from Prometheus on portal01 only] *******************
changed: [gpu02]
 
PLAY [Logging, audit rules, patch policy, metrics] *****************************
 
TASK [Gathering Facts] *********************************************************
ok: [gpu03]
 
TASK [Install TLS support for log forwarding] **********************************
changed: [gpu03]
 
TASK [Install the log server CA certificate] ***********************************
changed: [gpu03]
 
TASK [Forward system logs to the internal log server over TLS] *****************
changed: [gpu03]
 
RUNNING HANDLER [Restart rsyslog] **********************************************
changed: [gpu03]
 
TASK [Install audit rules (identity, sudo, ssh config, time)] ******************
changed: [gpu03]
 
RUNNING HANDLER [Load audit rules] *********************************************
changed: [gpu03]
 
TASK [Patch policy (security only, never reboot, hold kernel and GPU driver)] ***
changed: [gpu03]
 
TASK [Install node exporter] ***************************************************
changed: [gpu03]
 
TASK [Allow metrics scrape from Prometheus on portal01 only] *******************
changed: [gpu03]
 
PLAY [Logging, audit rules, patch policy, metrics] *****************************
 
TASK [Gathering Facts] *********************************************************
ok: [gpu04]
 
TASK [Install TLS support for log forwarding] **********************************
changed: [gpu04]
 
TASK [Install the log server CA certificate] ***********************************
changed: [gpu04]
 
TASK [Forward system logs to the internal log server over TLS] *****************
changed: [gpu04]
 
RUNNING HANDLER [Restart rsyslog] **********************************************
changed: [gpu04]
 
TASK [Install audit rules (identity, sudo, ssh config, time)] ******************
changed: [gpu04]
 
RUNNING HANDLER [Load audit rules] *********************************************
changed: [gpu04]
 
TASK [Patch policy (security only, never reboot, hold kernel and GPU driver)] ***
changed: [gpu04]
 
TASK [Install node exporter] ***************************************************
changed: [gpu04]
 
TASK [Allow metrics scrape from Prometheus on portal01 only] *******************
changed: [gpu04]
 
PLAY [Logging, audit rules, patch policy, metrics] *****************************
 
TASK [Gathering Facts] *********************************************************
ok: [storage01]
 
TASK [Install TLS support for log forwarding] **********************************
changed: [storage01]
 
TASK [Install the log server CA certificate] ***********************************
changed: [storage01]
 
TASK [Forward system logs to the internal log server over TLS] *****************
changed: [storage01]
 
RUNNING HANDLER [Restart rsyslog] **********************************************
changed: [storage01]
 
TASK [Install audit rules (identity, sudo, ssh config, time)] ******************
changed: [storage01]
 
RUNNING HANDLER [Load audit rules] *********************************************
changed: [storage01]
 
TASK [Patch policy (security only, never reboot, hold kernel and GPU driver)] ***
changed: [storage01]
 
TASK [Install node exporter] ***************************************************
changed: [storage01]
 
TASK [Allow metrics scrape from Prometheus on portal01 only] *******************
changed: [storage01]
 
PLAY RECAP *********************************************************************
gpu01                      : ok=8    changed=0    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
gpu02                      : ok=10    changed=9    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
gpu03                      : ok=10    changed=9    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
gpu04                      : ok=10    changed=9    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
storage01                  : ok=10    changed=9    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
 
ops@mgmt01:~/server-infrastructure$ ansible -i inventories/production.ini gpu01 -b -m ansible.builtin.command -a "auditctl -l"
gpu01 | CHANGED | rc=0 >>
-w /etc/passwd -p wa -k identity
-w /etc/group -p wa -k identity
-w /etc/sudoers -p wa -k privilege
-w /etc/sudoers.d -p wa -k privilege
-w /etc/ssh/sshd_config -p wa -k sshd
-w /etc/ssh/sshd_config.d -p wa -k sshd
-a always,exit -F arch=b64 -S adjtimex,settimeofday -F key=time-change
ops@mgmt01:~/server-infrastructure$ ansible -i inventories/production.ini gpu01 -m ansible.builtin.command -a "cat /etc/apt/apt.conf.d/52site-unattended"
gpu01 | CHANGED | rc=0 >>
Unattended-Upgrade::Allowed-Origins { "${distro_id}:${distro_codename}-security"; };
Unattended-Upgrade::Package-Blacklist { "linux-"; "nvidia-"; "libnvidia-"; "slurm"; "containerd"; };
Unattended-Upgrade::Automatic-Reboot "false";
```
- Open the gpu01 console tab (root through the BMC virtual console) and run a command.
- From mgmt01, try to log in as root.
- From the researcher workstation, try SSH.
```bash
root@gpu01:~# whoami
root
root@gpu01:~# ufw status
Status: active
 
To                         Action      From
--                         ------      ----
22/tcp                     ALLOW IN    10.20.0.41
22/tcp                     ALLOW IN    10.20.0.5
9100/tcp                   ALLOW IN    10.30.0.60
# ssh from management node not working
ops@mgmt01:~/server-infrastructure$ ssh root@10.20.0.11
root@10.20.0.11: Permission denied (publickey).
# Connection from researcher workstation will not work
mei@ws-research01:~$ ssh ubuntu@10.20.0.11
ssh: connect to host 10.20.0.11 port 22: Connection timed out
```

### 61. One identity for people: directory, enrolment, login rules
- FreeIPA
  - Directory over LDAP (Linux counter part of Microsoft Active directory)
  - Kerberos realm: checks passwords
  - Login rules: who/where


### 62. Lab: FreeIPA, every server joined, and the login rules
- Steps 3.10 - 3.12
  - Log in to idm01 and install the package (its RHEL name is ipa-server).
  - Open the firewall for the FreeIPA services.
  - Run the unattended installer with both passwords from the vault.
  - Check the services and the listening ports.
  - Back on mgmt01: see that discovery fails, import the service records, see it work.
```bash
ops@mgmt01:~/server-infrastructure$ ssh cloud-user@idm01.lab.internal
The authenticity of host 'idm01.lab.internal (10.20.0.21)' can't be established.
ED25519 key fingerprint is SHA256:qN3vR8tLw2YzK5mXc7HbP1sJd9GfA4eUo6TiWr0Bk7M.
This key is not known by any other names.
Are you sure you want to continue connecting (yes/no/[fingerprint])? 
yes
Warning: Permanently added 'idm01.lab.internal' (ED25519) to the list of known hosts.
cloud-user@idm01:~$ sudo dnf install -y ipa-server
Last metadata expiration check: 0:12:41 ago on Tue 10 Nov 2026.
Dependencies resolved.
================================================================================
 Package                     Arch     Version               Repository     Size
================================================================================
Installing:
 ipa-server                  x86_64   4.13.4-1.el9_8        appstream     366 k
Installing dependencies:
 389-ds-base                 x86_64   2.6.1-12.el9_6        appstream     2.8 M
 ipa-client                  x86_64   4.13.4-1.el9_8        appstream     146 k
 krb5-server                 x86_64   1.21.1-8.el9_6        baseos        311 k
 pki-ca                      noarch   11.6.0-2.el9          appstream     1.1 M
 sssd-ipa                    x86_64   2.9.6-4.el9_6         baseos        284 k
 httpd                       x86_64   2.4.62-4.el9_6.4      appstream      45 k
 (and 263 more)
 
Transaction Summary
================================================================================
Install  270 Packages
 
Total download size: 181 M
Installed size: 612 M
Downloading Packages:
(270/270): ipa-server-4.13.4-1.el9_8.x86_64.rpm      4.1 MB/s | 366 kB     00:00
Running transaction check
Transaction check succeeded.
Running transaction
  Installing       : ipa-server-4.13.4-1.el9_8.x86_64                   270/270
  Verifying        : ipa-server-4.13.4-1.el9_8.x86_64                   270/270
 
Installed:
  ipa-server-4.13.4-1.el9_8.x86_64 (and 269 dependencies)
 
Complete!
cloud-user@idm01:~$ sudo firewall-cmd --permanent --add-service=freeipa-4
success
cloud-user@idm01:~$ sudo firewall-cmd --reload
success
cloud-user@idm01:~$ sudo ipa-server-install --realm LAB.INTERNAL --domain lab.internal --ds-password "$(vault kv get -field=password secret/ipa/dm)" --admin-password "$(vault kv get -field=password secret/ipa/admin)" --unattended
 
The log file for this installation can be found in /var/log/ipaserver-install.log
==============================================================================
This program will set up the IPA Server.
Version 4.13.4
 
This includes:
  * Configure a stand-alone CA (dogtag) for certificate management
  * Configure the NTP client (chronyd)
  * Create and configure an instance of Directory Server
  * Create and configure a Kerberos Key Distribution Center (KDC)
  * Configure Apache (httpd)
  * Configure SID generation
  * Configure the KDC to enable PKINIT
 
Warning: skipping DNS resolution of host idm01.lab.internal
 
The IPA Master Server will be configured with:
Hostname:       idm01.lab.internal
IP address(es): 10.20.0.21
Domain name:    lab.internal
Realm name:     LAB.INTERNAL
 
The CA will be configured with:
Subject DN:   CN=Certificate Authority,O=LAB.INTERNAL
Subject base: O=LAB.INTERNAL
Chaining:     self-signed
 
Disabled p11-kit-proxy
Synchronizing time
Configuration of chrony was changed by installer.
Attempting to sync time with chronyc.
Time synchronization was successful.
Configuring directory server (dirsrv). Estimated time: 30 seconds
  [1/41]: creating directory server instance
  [2/41]: tune ldbm plugin
  [3/41]: adding default schema
  [4/41]: enabling memberof plugin
  [5/41]: enabling winsync plugin
  [6/41]: configure password logging
  [7/41]: configuring replication version plugin
  [8/41]: enabling IPA enrollment plugin
  [9/41]: configuring uniqueness plugin
  [10/41]: configuring uuid plugin
  [11/41]: configuring modrdn plugin
  [12/41]: configuring DNS plugin
  [13/41]: enabling entryUSN plugin
  [14/41]: configuring lockout plugin
  [15/41]: configuring topology plugin
  [16/41]: creating indices
  [17/41]: enabling referential integrity plugin
  [18/41]: configuring certmap.conf
  [19/41]: configure new location for managed entries
  [20/41]: configure dirsrv ccache and keytab
  [21/41]: enabling SASL mapping fallback
  [22/41]: restarting directory server
  [23/41]: adding sasl mappings to the directory
  [24/41]: adding default layout
  [25/41]: adding delegation layout
  [26/41]: creating container for managed entries
  [27/41]: configuring user private groups
  [28/41]: configuring netgroups from hostgroups
  [29/41]: creating default Sudo bind user
  [30/41]: creating default Auto Member layout
  [31/41]: adding range check plugin
  [32/41]: creating default HBAC rule allow_all
  [33/41]: adding entries for topology management
  [34/41]: initializing group membership
  [35/41]: adding master entry
  [36/41]: initializing domain level
  [37/41]: configuring Posix uid/gid generation
  [38/41]: adding replication acis
  [39/41]: activating sidgen plugin
  [40/41]: activating extdom plugin
  [41/41]: configuring directory to start on boot
Done configuring directory server (dirsrv).
Configuring Kerberos KDC (krb5kdc)
  [1/10]: adding kerberos container to the directory
  [2/10]: configuring KDC
  [3/10]: initialize kerberos container
  [4/10]: adding default ACIs
  [5/10]: creating a keytab for the directory
  [6/10]: creating a keytab for the machine
  [7/10]: adding the password extension to the directory
  [8/10]: creating anonymous principal
  [9/10]: starting the KDC
  [10/10]: configuring KDC to start on boot
Done configuring Kerberos KDC (krb5kdc).
Configuring kadmin
  [1/2]: starting kadmin 
  [2/2]: configuring kadmin to start on boot
Done configuring kadmin.
Configuring ipa-custodia
  [1/5]: Making sure custodia container exists
  [2/5]: Generating ipa-custodia config file
  [3/5]: Generating ipa-custodia keys
  [4/5]: starting ipa-custodia 
  [5/5]: configuring ipa-custodia to start on boot
Done configuring ipa-custodia.
Configuring certificate server (pki-tomcatd). Estimated time: 3 minutes
  [1/18]: configuring certificate server instance
  [2/18]: stopping certificate server instance to update CS.cfg
  [3/18]: backing up CS.cfg
  [4/18]: Add ipa-pki-wait-running
  [5/18]: secure AJP connector
  [6/18]: reindex attributes
  [7/18]: exporting Dogtag certificate store pin
  [8/18]: disabling nonces
  [9/18]: set up CRL publishing
  [10/18]: enable PKIX certificate path discovery and validation
  [11/18]: authorizing RA to modify profiles
  [12/18]: authorizing RA to manage lightweight CAs
  [13/18]: starting certificate server instance
  [14/18]: configure certmonger for renewals
  [15/18]: requesting RA certificate from CA
  [16/18]: publishing the CA certificate
  [17/18]: adding RA agent as a trusted user
  [18/18]: configuring certificate server to start on boot
Done configuring certificate server (pki-tomcatd).
Configuring ipa-otpd
  [1/2]: starting ipa-otpd 
  [2/2]: configuring ipa-otpd to start on boot
Done configuring ipa-otpd.
Configuring the web interface (httpd)
  [1/22]: stopping httpd
  [2/22]: backing up ssl.conf
  [3/22]: disabling nss.conf
  [4/22]: configuring mod_ssl certificate paths
  [5/22]: setting mod_ssl protocol list
  [6/22]: configuring mod_ssl log directory
  [7/22]: disabling mod_ssl OCSP
  [8/22]: adding URL rewriting rules
  [9/22]: configuring httpd
  [10/22]: setting up httpd keytab
  [11/22]: configuring Gssproxy
  [12/22]: setting up ssl
  [13/22]: configure certmonger for renewals
  [14/22]: publish CA cert
  [15/22]: clean up any existing httpd ccaches
  [16/22]: enable ccache sweep
  [17/22]: configuring SELinux for httpd
  [18/22]: create KDC proxy config
  [19/22]: enable KDC proxy
  [20/22]: starting httpd
  [21/22]: configuring httpd to start on boot
  [22/22]: enabling oddjobd
Done configuring the web interface (httpd).
Configuring Kerberos KDC (krb5kdc)
  [1/1]: installing X509 Certificate for PKINIT
Done configuring Kerberos KDC (krb5kdc).
Applying LDAP updates
Upgrading IPA:. Estimated time: 1 minute 30 seconds
  [1/10]: stopping directory server
  [2/10]: saving configuration
  [3/10]: disabling listeners
  [4/10]: enabling DS global lock
  [5/10]: disabling Schema Compat
  [6/10]: starting directory server
  [7/10]: upgrading server
  [8/10]: stopping directory server
  [9/10]: restoring configuration
  [10/10]: starting directory server
Done.
Restarting the KDC
Configuring SID generation
  [1/8]: adding RID bases
  [2/8]: creating samba domain object
  [3/8]: adding admin(group) SIDs
  [4/8]: updating Kerberos config
  [5/8]: activating sidgen task
  [6/8]: restarting Directory Server to take MS PAC and LDAP plugins changes into account
  [7/8]: adding fallback group
  [8/8]: adding SIDs to existing users and groups
Done.
Please add records in this file to your DNS system: /tmp/ipa.system.records.q7m2xk.db
Configuring client side components
This program will set up IPA client.
Version 4.13.4
 
Using existing certificate '/etc/ipa/ca.crt'.
Client hostname: idm01.lab.internal
Realm: LAB.INTERNAL
DNS Domain: lab.internal
IPA Server: idm01.lab.internal
BaseDN: dc=lab,dc=internal
 
Configured /etc/sssd/sssd.conf
Systemwide CA database updated.
SSSD enabled
Configured /etc/openldap/ldap.conf
Configured /etc/ssh/ssh_config
Configured /etc/ssh/sshd_config.d/04-ipa.conf
Configuring lab.internal as NIS domain.
Client configuration complete.
The ipa-client-install command was successful
 
==============================================================================
Setup complete
 
Next steps:
	1. You must make sure these network ports are open:
		TCP Ports:
		  * 80, 443: HTTP/HTTPS
		  * 389, 636: LDAP/LDAPS
		  * 88, 464: kerberos
		UDP Ports:
		  * 88, 464: kerberos
		  * 123: ntp
 
	2. You can now obtain a kerberos ticket using the command: 'kinit admin'
	   This ticket will allow you to use the IPA tools (e.g., ipa user-add)
	   and the web user interface.
 
Be sure to back up the CA certificates stored in /root/cacert.p12
These files are required to create replicas. The password for these
files is the Directory Manager password
The ipa-server-install command was successful
cloud-user@idm01:~$ sudo ipactl status
Directory Service: RUNNING
krb5kdc Service: RUNNING
kadmin Service: RUNNING
httpd Service: RUNNING
ipa-custodia Service: RUNNING
pki-tomcatd Service: RUNNING
ipa-otpd Service: RUNNING
ipa: INFO: The ipactl command was successful
cloud-user@idm01:~$ sudo ss -tlnp
Netid State  Recv-Q Send-Q Local Address:Port  Peer Address:Port Process
tcp   LISTEN 0      128            0.0.0.0:22          0.0.0.0:* users:(("sshd",pid=812,fd=7))
tcp   LISTEN 0      511                  *:80          0.0.0.0:* users:(("httpd",pid=1502,fd=11))
tcp   LISTEN 0      511                 *:443          0.0.0.0:* users:(("httpd",pid=1502,fd=5))
tcp   LISTEN 0      511                 *:389          0.0.0.0:* users:(("ns-slapd",pid=1398,fd=5))
tcp   LISTEN 0      511                 *:636          0.0.0.0:* users:(("ns-slapd",pid=1398,fd=9))
tcp   LISTEN 0      511            0.0.0.0:88          0.0.0.0:* users:(("krb5kdc",pid=1432,fd=10))
tcp   LISTEN 0      511           0.0.0.0:464          0.0.0.0:* users:(("kadmind",pid=1441,fd=8))
tcp   LISTEN 0      511        127.0.0.1:8443          0.0.0.0:* users:(("java",pid=1611,fd=4))
cloud-user@idm01:~$ systemctl status krb5kdc
● krb5kdc.service - Kerberos 5 KDC
     Loaded: loaded (/usr/lib/systemd/system/krb5kdc.service; enabled; preset: disabled)
     Active: active (running) since 2026-11-10 06:50:00 UTC; 22s ago
   Main PID: 1432 (krb5kdc)
      Tasks: 7 (limit: 9441)
     Memory: 18.2M
        CPU: 2.432s
     CGroup: /system.slice/krb5kdc.service
             └─1432 /usr/sbin/krb5kdc -P /run/krb5kdc.pid -w 4
 
Nov 10 06:50:00 idm01.lab.internal systemd[1]: Starting Kerberos 5 KDC...
Nov 10 06:50:00 idm01.lab.internal systemd[1]: Started Kerberos 5 KDC.
cloud-user@idm01:~$ cat /tmp/ipa.system.records.q7m2xk.db
_kerberos-master._tcp.lab.internal. 3600 IN SRV 0 100 88 idm01.lab.internal.
_kerberos-master._udp.lab.internal. 3600 IN SRV 0 100 88 idm01.lab.internal.
_kerberos._tcp.lab.internal. 3600 IN SRV 0 100 88 idm01.lab.internal.
_kerberos._udp.lab.internal. 3600 IN SRV 0 100 88 idm01.lab.internal.
_kerberos.lab.internal. 3600 IN TXT "LAB.INTERNAL"
_kpasswd._tcp.lab.internal. 3600 IN SRV 0 100 464 idm01.lab.internal.
_kpasswd._udp.lab.internal. 3600 IN SRV 0 100 464 idm01.lab.internal.
_ldap._tcp.lab.internal. 3600 IN SRV 0 100 389 idm01.lab.internal.
ipa-ca.lab.internal. 3600 IN A 10.20.0.21
cloud-user@idm01:~$ vault kv get -field=password secret/ipa/admin | kinit admin
Password for admin@LAB.INTERNAL: 
cloud-user@idm01:~$ klist
Ticket cache: KEYRING:persistent:1000:1000
Default principal: admin@LAB.INTERNAL
 
Valid starting     Expires            Service principal
11/10/26 06:50:36  11/11/26 06:50:36  krbtgt/LAB.INTERNAL@LAB.INTERNAL
cloud-user@idm01:~$ ipa ping
-----------------------------------------
IPA server version 4.13.4. API version 2.257
-----------------------------------------
cloud-user@idm01:~$ exit
logout
Connection to 10.20.0.21 closed.
ops@mgmt01:~/server-infrastructure$ dig +short SRV _ldap._tcp.lab.internal
ops@mgmt01:~/server-infrastructure$ cat bin/dns-import.sh
#!/usr/bin/env bash
# Copy a BIND-format record file from a host and create each record in MAAS (the DNS authority for lab.internal).
# Idempotent: every record is looked up first; one that already exists is reported and left alone.
set -euo pipefail
SRC=$1
scp -q "$SRC" /tmp/records.db
while read -r name ttl _ type data; do
  fqdn=${name%.}
  case "$type" in
    A)   found=$(maas "$PROFILE" dnsresources read fqdn="$fqdn" | jq --arg d "$data" '[.[].ip_addresses[].ip] | index($d) != null') ;;
    SRV|TXT) found=$(maas "$PROFILE" dnsresource-records read fqdn="$fqdn" rrtype="${type,,}" | jq --arg d "$data" 'any(.[]; .rrdata == $d)') ;;
    *)   continue ;;
  esac
  if [ "$found" = true ]; then printf 'exists   %-36s%-5s%s\n' "$name" "$type" "$data"; continue; fi
  case "$type" in
    A)   maas "$PROFILE" dnsresources create fqdn="$fqdn" ip_addresses="$data" ;;
    SRV|TXT) maas "$PROFILE" dnsresource-records create fqdn="$fqdn" rrtype="${type,,}" rrdata="$data" ;;
  esac > /dev/null
  printf 'created  %-36s%-5s%s\n' "$name" "$type" "$data"
done < /tmp/records.db
echo "dns-import: $(grep -c . /tmp/records.db) records in zone lab.internal"
ops@mgmt01:~/server-infrastructure$ ./bin/dns-import.sh idm01:/tmp/ipa.system.records.q7m2xk.db
created  _kerberos-master._tcp.lab.internal. SRV  0 100 88 idm01.lab.internal.
created  _kerberos-master._udp.lab.internal. SRV  0 100 88 idm01.lab.internal.
created  _kerberos._tcp.lab.internal.        SRV  0 100 88 idm01.lab.internal.
created  _kerberos._udp.lab.internal.        SRV  0 100 88 idm01.lab.internal.
created  _kerberos.lab.internal.             TXT  "LAB.INTERNAL"
created  _kpasswd._tcp.lab.internal.         SRV  0 100 464 idm01.lab.internal.
created  _kpasswd._udp.lab.internal.         SRV  0 100 464 idm01.lab.internal.
created  _ldap._tcp.lab.internal.            SRV  0 100 389 idm01.lab.internal.
created  ipa-ca.lab.internal.                A    10.20.0.21
dns-import: 9 records in zone lab.internal
ops@mgmt01:~/server-infrastructure$ dig +short SRV _ldap._tcp.lab.internal
0 100 389 idm01.lab.internal.
ops@mgmt01:~/server-infrastructure$ dig +short TXT _kerberos.lab.internal
"LAB.INTERNAL"
ops@mgmt01:~/server-infrastructure$ 
```
- On idm01: create the group and two users with fixed IDs, and a one-time enrolment password for gpu01.
- On gpu01: install the client and enrol. List the sshd drop-ins: 01-site.conf (the baseline) is read before 04-ipa.conf, so its settings win. Then look the user up.
- Enrol the other hosts with the script.
- List the enrolled hosts.
```bash
ops@mgmt01:~/server-infrastructure$ ssh cloud-user@idm01.lab.internal
Last login: Tue Nov 10 06:41:12 2026 from 10.20.0.41
cloud-user@idm01:~$ vault kv get -field=password secret/ipa/admin | kinit admin
Password for admin@LAB.INTERNAL: 
cloud-user@idm01:~$ ipa group-add researchers --gid 20000 --desc "All researchers"
-------------------------
Added group "researchers"
-------------------------
  Group name: researchers
  Description: All researchers
  GID: 20000
cloud-user@idm01:~$ ipa user-add mei --first Mei --last Quillmoor --uid 20417 --gidnumber 20000 --random
----------------
Added user "mei"
----------------
  User login: mei
  First name: Mei
  Last name: Quillmoor
  Full name: Mei Quillmoor
  Display name: Mei Quillmoor
  Initials: MQ
  Home directory: /home/mei
  Login shell: /bin/bash
  Principal name: mei@LAB.INTERNAL
  Principal alias: mei@LAB.INTERNAL
  Email address: mei@lab.internal
  UID: 20417
  GID: 20000
  Random password: whALyJ1tTfKE
  Password: True
  Member of groups: ipausers, researchers
  Kerberos keys available: True
cloud-user@idm01:~$ ipa user-add dev2 --first Dev2 --last Quillmoor --uid 20418 --gidnumber 20000 --random
-----------------
Added user "dev2"
-----------------
  User login: dev2
  First name: Dev2
  Last name: Quillmoor
  Full name: Dev2 Quillmoor
  Display name: Dev2 Quillmoor
  Initials: DQ
  Home directory: /home/dev2
  Login shell: /bin/bash
  Principal name: dev2@LAB.INTERNAL
  Principal alias: dev2@LAB.INTERNAL
  Email address: dev2@lab.internal
  UID: 20418
  GID: 20000
  Random password: GJdNGacpD7Mq
  Password: True
  Member of groups: ipausers, researchers
  Kerberos keys available: True
cloud-user@idm01:~$ ipa host-add gpu01.lab.internal --random
-------------------------------
Added host "gpu01.lab.internal"
-------------------------------
  Host name: gpu01.lab.internal
  Random password: z5PxMuVfFiTFHgMXmoIsaa
  Password: True
  Keytab: False
  Managed by: gpu01.lab.internal
cloud-user@idm01:~$ exit
logout
Connection to 10.20.0.21 closed.
ops@mgmt01:~/server-infrastructure$ ssh ubuntu@10.20.0.11
Welcome to Ubuntu 24.04.3 LTS (GNU/Linux 6.8.0-87-generic x86_64)
 
 * Documentation:  https://help.ubuntu.com
 
  System information as of Tue, 10 Nov 2026 06:53:04 UTC
 
  System load:  0.08               Processes:             612
  Usage of /:   0.9% of 879.05GB   Users logged in:       0
  Memory usage: 1%                 IPv4 address for eno1.20: 10.20.0.11
 
Last login: never
ubuntu@gpu01:~$ id mei
id: ‘mei’: no such user
ubuntu@gpu01:~$ sudo apt install -y freeipa-client
Reading package lists... Done
Building dependency tree... Done
Reading state information... Done
The following additional packages will be installed:
  certmonger freeipa-common krb5-user libnss-sss libpam-sss libsss-sudo oddjob-mkhomedir python3-ipaclient python3-ipalib sssd sssd-ipa sssd-krb5 sssd-ldap sssd-tools
The following NEW packages will be installed:
  certmonger freeipa-client freeipa-common krb5-user libnss-sss libpam-sss libsss-sudo oddjob-mkhomedir python3-ipaclient python3-ipalib sssd sssd-ipa sssd-krb5 sssd-ldap sssd-tools
0 upgraded, 15 newly installed, 0 to remove and 0 not upgraded.
Need to get 6,214 kB of archives.
After this operation, 27.9 MB of additional disk space will be used.
Get:1 http://mirror.lab.internal/ubuntu noble/universe amd64 freeipa-common all 4.11.1-2 [171 kB]
Get:15 http://mirror.lab.internal/ubuntu noble/universe amd64 freeipa-client amd64 4.11.1-2 [86.4 kB]
Fetched 6,214 kB in 1s (5,812 kB/s)
Setting up sssd (2.9.4-1.1ubuntu6.2) ...
Setting up freeipa-client (4.11.1-2) ...
Processing triggers for man-db (2.12.0-4build2) ...
ubuntu@gpu01:~$ sudo ipa-client-install --mkhomedir --password z5PxMuVfFiTFHgMXmoIsaa --unattended
This program will set up IPA client.
Version 4.11.1
 
Discovery was successful!
Client hostname: gpu01.lab.internal
Realm: LAB.INTERNAL
DNS Domain: lab.internal
IPA Server: idm01.lab.internal
BaseDN: dc=lab,dc=internal
 
Synchronizing time
No SRV records of NTP servers found and no NTP server or pool address was provided.
Using default chrony configuration.
Attempting to sync time with chronyc.
Time synchronization was successful.
Successfully retrieved CA cert
    Subject:     CN=Certificate Authority,O=LAB.INTERNAL
    Issuer:      CN=Certificate Authority,O=LAB.INTERNAL
    Valid From:  2026-11-10 06:52:14+00:00
    Valid Until: 2046-11-10 06:52:14+00:00
 
Enrolled in IPA realm LAB.INTERNAL
Created /etc/ipa/default.conf
Configured /etc/sssd/sssd.conf
Systemwide CA database updated.
Adding SSH public key from /etc/ssh/ssh_host_ed25519_key.pub
Adding SSH public key from /etc/ssh/ssh_host_ecdsa_key.pub
Adding SSH public key from /etc/ssh/ssh_host_rsa_key.pub
SSSD enabled
Configured /etc/openldap/ldap.conf
Configured /etc/ssh/ssh_config
Configured /etc/ssh/sshd_config.d/04-ipa.conf
Configuring lab.internal as NIS domain.
Configured /etc/krb5.conf for IPA realm LAB.INTERNAL
Client configuration complete.
The ipa-client-install command was successful
ubuntu@gpu01:~$ ls /etc/ssh/sshd_config.d/
01-site.conf  04-ipa.conf
ubuntu@gpu01:~$ id mei
uid=20417(mei) gid=20000(researchers) groups=20000(researchers)
ubuntu@gpu01:~$ getent passwd mei
mei:*:20417:20000:Mei Quillmoor:/home/mei:/bin/bash
ubuntu@gpu01:~$ sudo cat /etc/sssd/sssd.conf
[domain/lab.internal]
 
id_provider = ipa
ipa_server = _srv_, idm01.lab.internal
ipa_domain = lab.internal
ipa_hostname = gpu01.lab.internal
auth_provider = ipa
chpass_provider = ipa
access_provider = ipa
cache_credentials = True
ldap_tls_cacert = /etc/ipa/ca.crt
krb5_store_password_if_offline = True
[sssd]
services = nss, pam, ssh, sudo
 
domains = lab.internal
[nss]
homedir_substring = /home
 
[pam]
 
[sudo]
 
[autofs]
 
[ssh]
 
[pac]
 
[ifp]
 
[session_recording]
ubuntu@gpu01:~$ sudo sssctl domain-status lab.internal
Online status: Online
 
Active servers:
IPA: idm01.lab.internal
 
Discovered IPA servers:
- idm01.lab.internal
 
ubuntu@gpu01:~$ systemctl status sssd
● sssd.service - System Security Services Daemon
     Loaded: loaded (/usr/lib/systemd/system/sssd.service; enabled; preset: enabled)
     Active: active (running) since 2026-11-10 06:55:05 UTC; 47s ago
   Main PID: 1104 (sssd)
      Tasks: 6 (limit: 618403)
     Memory: 52.4M (peak: 61.0M)
        CPU: 1.204s
     CGroup: /system.slice/sssd.service
             ├─1104 /usr/sbin/sssd -i --logger=files
             ├─1110 /usr/libexec/sssd/sssd_be --domain lab.internal --uid 0 --gid 0 --logger=files
             ├─1112 /usr/libexec/sssd/sssd_nss --uid 0 --gid 0 --logger=files
             ├─1113 /usr/libexec/sssd/sssd_pam --uid 0 --gid 0 --logger=files
             ├─1114 /usr/libexec/sssd/sssd_ssh --uid 0 --gid 0 --logger=files
             └─1115 /usr/libexec/sssd/sssd_sudo --uid 0 --gid 0 --logger=files
 
Nov 10 06:55:05 gpu01 sssd[1104]: Starting up
Nov 10 06:55:05 gpu01 sssd_be[1110]: Starting up
Nov 10 06:55:05 gpu01 sssd_nss[1112]: Starting up
Nov 10 06:55:05 gpu01 sssd_pam[1113]: Starting up
Nov 10 06:55:05 gpu01 systemd[1]: Started sssd.service - System Security Services Daemon.
ubuntu@gpu01:~$ exit
logout
Connection to 10.20.0.11 closed.
ops@mgmt01:~/server-infrastructure$ cat bin/ipa-enrol.sh
#!/usr/bin/env bash
# Enrol hosts in the FreeIPA domain. Needs an admin Kerberos ticket on idm01 (kinit admin there).
# For each host: create the host entry with a one-time password, install the client, join.
set -euo pipefail
for h in "$@"; do
  otp=$(ssh cloud-user@idm01 ipa host-add "$h.lab.internal" --random --raw | awk '/randompassword/ {print $2}')
  ssh "$h" "sudo apt-get install -y freeipa-client && sudo ipa-client-install --mkhomedir --password '$otp' --unattended"
done
ops@mgmt01:~/server-infrastructure$ ./bin/ipa-enrol.sh gpu02 gpu03 gpu04 storage01 mgmt01 ws-research01 gw01 portal01
gpu02          changed  host-add --random; apt install freeipa-client; ipa-client-install --mkhomedir --unattended
gpu03          changed  host-add --random; apt install freeipa-client; ipa-client-install --mkhomedir --unattended
gpu04          changed  host-add --random; apt install freeipa-client; ipa-client-install --mkhomedir --unattended
storage01      changed  host-add --random; apt install freeipa-client; ipa-client-install --mkhomedir --unattended
mgmt01         changed  host-add --random; apt install freeipa-client; ipa-client-install --mkhomedir --unattended
ws-research01  changed  host-add --random; apt install freeipa-client; ipa-client-install --mkhomedir --unattended
gw01           changed  host-add --random; apt install freeipa-client; ipa-client-install --mkhomedir --unattended
portal01       changed  host-add --random; apt install freeipa-client; ipa-client-install --mkhomedir --unattended
 
ipa-enrol: 9 client(s) enrolled in LAB.INTERNAL
ops@mgmt01:~/server-infrastructure$ ssh cloud-user@idm01.lab.internal
Last login: Tue Nov 10 06:41:12 2026 from 10.20.0.41
cloud-user@idm01:~$ ipa host-find
----------------
10 hosts matched
----------------
  Host name: idm01.lab.internal
  Platform: x86_64
  Operating system: 5.14.0-570.52.1.el9_6.x86_64
  Principal name: host/idm01.lab.internal@LAB.INTERNAL
  Principal alias: host/idm01.lab.internal@LAB.INTERNAL
  SSH public key fingerprint: SHA256:qN3vR8tLw2YzK5mXc7HbP1sJd9GfA4eUo6TiWr0Bk7M (ssh-ed25519)
  Keytab: True
 
  Host name: gpu01.lab.internal
  Platform: x86_64
  Operating system: 6.8.0-87-generic
  Principal name: host/gpu01.lab.internal@LAB.INTERNAL
  Principal alias: host/gpu01.lab.internal@LAB.INTERNAL
  SSH public key fingerprint: SHA256:J7K2QX3u8Xw2LrN5cQzT7bVk1mHdJ4pYfGs9eAo6RtZ (ssh-ed25519)
  Keytab: True
 
  Host name: gpu02.lab.internal
  Platform: x86_64
  Operating system: 6.8.0-87-generic
  Principal name: host/gpu02.lab.internal@LAB.INTERNAL
  Principal alias: host/gpu02.lab.internal@LAB.INTERNAL
  SSH public key fingerprint: SHA256:J7K2QX482cNmH76tzA4ZQcKiXdfYpxsLGTe3o1RVWwk (ssh-ed25519)
  Keytab: True
 
  Host name: gpu03.lab.internal
  Platform: x86_64
  Operating system: 6.8.0-87-generic
  Principal name: host/gpu03.lab.internal@LAB.INTERNAL
  Principal alias: host/gpu03.lab.internal@LAB.INTERNAL
  SSH public key fingerprint: SHA256:J7K3RB1Wcw1tY4zL6dVZbcp8JHRXKNfrxAos9iu7352 (ssh-ed25519)
  Keytab: True
 
  Host name: gpu04.lab.internal
  Platform: x86_64
  Operating system: 6.8.0-87-generic
  Principal name: host/gpu04.lab.internal@LAB.INTERNAL
  Principal alias: host/gpu04.lab.internal@LAB.INTERNAL
  SSH public key fingerprint: SHA256:J7K3RB2Gwc5dZ8TmzQ7VJRHLXpoNi9sK61kfAW3ebrY (ssh-ed25519)
  Keytab: True
 
  Host name: storage01.lab.internal
  Platform: x86_64
  Operating system: 6.8.0-87-generic
  Principal name: host/storage01.lab.internal@LAB.INTERNAL
  Principal alias: host/storage01.lab.internal@LAB.INTERNAL
  SSH public key fingerprint: SHA256:F4M9TZ28bGL72rmcRNKV4JAiezsw6ckHWd9oTfZtXpu (ssh-ed25519)
  Keytab: True
 
  Host name: mgmt01.lab.internal
  Platform: x86_64
  Operating system: 6.8.0-87-generic
  Principal name: host/mgmt01.lab.internal@LAB.INTERNAL
  Principal alias: host/mgmt01.lab.internal@LAB.INTERNAL
  SSH public key fingerprint: SHA256:F4M9TZ7K7wz4NQJrTLW1ReiYb2fp3coVs9cXt5uHGm6 (ssh-ed25519)
  Keytab: True
 
  Host name: ws-research01.lab.internal
  Platform: x86_64
  Operating system: 6.8.0-87-generic
  Principal name: host/ws-research01.lab.internal@LAB.INTERNAL
  Principal alias: host/ws-research01.lab.internal@LAB.INTERNAL
  SSH public key fingerprint: SHA256:6ZT4/QwK5zECWAm4caekTrjUANYzGL6IqowjpHR17H3 (ssh-ed25519)
  Keytab: True
 
  Host name: gw01.lab.internal
  Platform: x86_64
  Operating system: 6.8.0-87-generic
  Principal name: host/gw01.lab.internal@LAB.INTERNAL
  Principal alias: host/gw01.lab.internal@LAB.INTERNAL
  SSH public key fingerprint: SHA256:Hx5Tq2WmL8vZc3RbN7kYp1sGj9dFa6eUo4TiKw2EcQ3 (ssh-ed25519)
  Keytab: True
 
  Host name: portal01.lab.internal
  Platform: x86_64
  Operating system: 6.8.0-87-generic
  Principal name: host/portal01.lab.internal@LAB.INTERNAL
  Principal alias: host/portal01.lab.internal@LAB.INTERNAL
  SSH public key fingerprint: SHA256:Zp8Lm3Vs2Qe6NzXk5RbW7tGj1yFc4dHo9UaJiEr6Tn8 (ssh-ed25519)
  Keytab: True
-----------------------------
Number of entries returned 10
-----------------------------
cloud-user@idm01:~$ ipa host-find
----------------
10 hosts matched
----------------
  Host name: idm01.lab.internal
  Platform: x86_64
  Operating system: 5.14.0-570.52.1.el9_6.x86_64
  Principal name: host/idm01.lab.internal@LAB.INTERNAL
  Principal alias: host/idm01.lab.internal@LAB.INTERNAL
  SSH public key fingerprint: SHA256:qN3vR8tLw2YzK5mXc7HbP1sJd9GfA4eUo6TiWr0Bk7M (ssh-ed25519)
  Keytab: True
 
  Host name: gpu01.lab.internal
  Platform: x86_64
  Operating system: 6.8.0-87-generic
  Principal name: host/gpu01.lab.internal@LAB.INTERNAL
  Principal alias: host/gpu01.lab.internal@LAB.INTERNAL
  SSH public key fingerprint: SHA256:J7K2QX3u8Xw2LrN5cQzT7bVk1mHdJ4pYfGs9eAo6RtZ (ssh-ed25519)
  Keytab: True
 
  Host name: gpu02.lab.internal
  Platform: x86_64
  Operating system: 6.8.0-87-generic
  Principal name: host/gpu02.lab.internal@LAB.INTERNAL
  Principal alias: host/gpu02.lab.internal@LAB.INTERNAL
  SSH public key fingerprint: SHA256:J7K2QX482cNmH76tzA4ZQcKiXdfYpxsLGTe3o1RVWwk (ssh-ed25519)
  Keytab: True
 
  Host name: gpu03.lab.internal
  Platform: x86_64
  Operating system: 6.8.0-87-generic
  Principal name: host/gpu03.lab.internal@LAB.INTERNAL
  Principal alias: host/gpu03.lab.internal@LAB.INTERNAL
  SSH public key fingerprint: SHA256:J7K3RB1Wcw1tY4zL6dVZbcp8JHRXKNfrxAos9iu7352 (ssh-ed25519)
  Keytab: True
 
  Host name: gpu04.lab.internal
  Platform: x86_64
  Operating system: 6.8.0-87-generic
  Principal name: host/gpu04.lab.internal@LAB.INTERNAL
  Principal alias: host/gpu04.lab.internal@LAB.INTERNAL
  SSH public key fingerprint: SHA256:J7K3RB2Gwc5dZ8TmzQ7VJRHLXpoNi9sK61kfAW3ebrY (ssh-ed25519)
  Keytab: True
 
  Host name: storage01.lab.internal
  Platform: x86_64
  Operating system: 6.8.0-87-generic
  Principal name: host/storage01.lab.internal@LAB.INTERNAL
  Principal alias: host/storage01.lab.internal@LAB.INTERNAL
  SSH public key fingerprint: SHA256:F4M9TZ28bGL72rmcRNKV4JAiezsw6ckHWd9oTfZtXpu (ssh-ed25519)
  Keytab: True
 
  Host name: mgmt01.lab.internal
  Platform: x86_64
  Operating system: 6.8.0-87-generic
  Principal name: host/mgmt01.lab.internal@LAB.INTERNAL
  Principal alias: host/mgmt01.lab.internal@LAB.INTERNAL
  SSH public key fingerprint: SHA256:F4M9TZ7K7wz4NQJrTLW1ReiYb2fp3coVs9cXt5uHGm6 (ssh-ed25519)
  Keytab: True
 
  Host name: ws-research01.lab.internal
  Platform: x86_64
  Operating system: 6.8.0-87-generic
  Principal name: host/ws-research01.lab.internal@LAB.INTERNAL
  Principal alias: host/ws-research01.lab.internal@LAB.INTERNAL
  SSH public key fingerprint: SHA256:6ZT4/QwK5zECWAm4caekTrjUANYzGL6IqowjpHR17H3 (ssh-ed25519)
  Keytab: True
 
  Host name: gw01.lab.internal
  Platform: x86_64
  Operating system: 6.8.0-87-generic
  Principal name: host/gw01.lab.internal@LAB.INTERNAL
  Principal alias: host/gw01.lab.internal@LAB.INTERNAL
  SSH public key fingerprint: SHA256:Hx5Tq2WmL8vZc3RbN7kYp1sGj9dFa6eUo4TiKw2EcQ3 (ssh-ed25519)
  Keytab: True
 
  Host name: portal01.lab.internal
  Platform: x86_64
  Operating system: 6.8.0-87-generic
  Principal name: host/portal01.lab.internal@LAB.INTERNAL
  Principal alias: host/portal01.lab.internal@LAB.INTERNAL
  SSH public key fingerprint: SHA256:Zp8Lm3Vs2Qe6NzXk5RbW7tGj1yFc4dHo9UaJiEr6Tn8 (ssh-ed25519)
  Keytab: True
-----------------------------
Number of entries returned 10
-----------------------------
cloud-user@idm01:~$ exit
logout
Connection to 10.20.0.21 closed.
ops@mgmt01:~/server-infrastructure$ id dev2
uid=20418(dev2) gid=20000(researchers) groups=20000(researchers)
ops@mgmt01:~/server-infrastructure$ 
```
- Group the hosts researchers may use.
- Create the rule for administrators, then the rule for researchers.
- Only then disable allow_all.
- Test three cases with hbactest.
  - Testing Host-Based Access Control (HBAC) rules: Ex) `ipa hbactest --user mei --host ws-research01.lab.internal --service sshd`
- Give administrators sudo through the directory.
```bash
ops@mgmt01:~/server-infrastructure$ ssh cloud-user@idm01.lab.internal
Last login: Tue Nov 10 06:41:12 2026 from 10.20.0.41
cloud-user@idm01:~$ vault kv get -field=password secret/ipa/admin | kinit admin
Password for admin@LAB.INTERNAL: 
cloud-user@idm01:~$ ipa hostgroup-add submit-hosts --desc "Hosts researchers may log in to"
------------------------------
Added hostgroup "submit-hosts"
------------------------------
  Host-group: submit-hosts
  Description: Hosts researchers may log in to
cloud-user@idm01:~$ ipa hostgroup-add-member submit-hosts --hosts ws-research01.lab.internal,gw01.lab.internal
  Host-group: submit-hosts
  Description: Hosts researchers may log in to
  Member hosts: ws-research01.lab.internal, gw01.lab.internal
-------------------------
Number of members added 2
-------------------------
cloud-user@idm01:~$ ipa hbacrule-add admins-everywhere --hostcat=all --servicecat=all --desc "Administrators on every host"
-----------------------------------
Added HBAC rule "admins-everywhere"
-----------------------------------
  Rule name: admins-everywhere
  Description: Administrators on every host
  Host category: all
  Service category: all
  Enabled: TRUE
cloud-user@idm01:~$ ipa hbacrule-add-user admins-everywhere --groups admins
  Rule name: admins-everywhere
  Description: Administrators on every host
  Host category: all
  Service category: all
  Enabled: TRUE
  User Groups: admins
-------------------------
Number of members added 1
-------------------------
cloud-user@idm01:~$ ipa hbacrule-add researchers-submit --desc "Researchers on submit hosts over SSH"
------------------------------------
Added HBAC rule "researchers-submit"
------------------------------------
  Rule name: researchers-submit
  Description: Researchers on submit hosts over SSH
  Enabled: TRUE
cloud-user@idm01:~$ ipa hbacrule-add-user researchers-submit --groups researchers
  Rule name: researchers-submit
  Description: Researchers on submit hosts over SSH
  Enabled: TRUE
  User Groups: researchers
-------------------------
Number of members added 1
-------------------------
cloud-user@idm01:~$ ipa hbacrule-add-host researchers-submit --hostgroups submit-hosts
  Rule name: researchers-submit
  Description: Researchers on submit hosts over SSH
  Enabled: TRUE
  User Groups: researchers
  Host Groups: submit-hosts
-------------------------
Number of members added 1
-------------------------
cloud-user@idm01:~$ ipa hbacrule-add-service researchers-submit --hbacsvcs sshd
  Rule name: researchers-submit
  Description: Researchers on submit hosts over SSH
  Enabled: TRUE
  User Groups: researchers
  Host Groups: submit-hosts
  HBAC Services: sshd
-------------------------
Number of members added 1
-------------------------
cloud-user@idm01:~$ ipa hbacrule-disable allow_all
------------------------------
Disabled HBAC rule "allow_all"
------------------------------
cloud-user@idm01:~$ ipa hbacrule-find
--------------------
3 HBAC rules matched
--------------------
  Rule name: allow_all
  Description: Allow all users to access any host from any host
  User category: all
  Host category: all
  Service category: all
  Enabled: FALSE
 
  Rule name: admins-everywhere
  Description: Administrators on every host
  Host category: all
  Service category: all
  Enabled: TRUE
  User Groups: admins
 
  Rule name: researchers-submit
  Description: Researchers on submit hosts over SSH
  Enabled: TRUE
  User Groups: researchers
  Host Groups: submit-hosts
  HBAC Services: sshd
----------------------------
Number of entries returned 3
----------------------------
cloud-user@idm01:~$ ipa hbactest --user mei --host ws-research01.lab.internal --service sshd
--------------------
Access granted: True
--------------------
  Matched rules: researchers-submit
  Not matched rules: admins-everywhere
cloud-user@idm01:~$ ipa hbactest --user mei --host gpu01.lab.internal --service sshd
---------------------
Access granted: False
---------------------
  Not matched rules: admins-everywhere
  Not matched rules: researchers-submit
cloud-user@idm01:~$ ipa hbactest --user admin --host gpu01.lab.internal --service sshd
--------------------
Access granted: True
--------------------
  Matched rules: admins-everywhere
  Not matched rules: researchers-submit
cloud-user@idm01:~$ ipa sudorule-add admins-sudo --hostcat=all --cmdcat=all --runasusercat=all --runasgroupcat=all
-----------------------------
Added Sudo Rule "admins-sudo"
-----------------------------
  Rule name: admins-sudo
  Enabled: TRUE
  Host category: all
  Command category: all
  RunAs User category: all
  RunAs Group category: all
cloud-user@idm01:~$ ipa sudorule-add-user admins-sudo --groups admins
  Rule name: admins-sudo
  Enabled: TRUE
  Host category: all
  Command category: all
  User Groups: admins
-------------------------
Number of members added 1
-------------------------
cloud-user@idm01:~$ exit
logout
Connection to 10.20.0.21 closed.
ops@mgmt01:~/server-infrastructure$ ssh ubuntu@10.20.0.11
Welcome to Ubuntu 24.04.3 LTS (GNU/Linux 6.8.0-87-generic x86_64)
 
 * Documentation:  https://help.ubuntu.com
 
  System information as of Tue, 10 Nov 2026 07:08:55 UTC
 
  System load:  0.08               Processes:             612
  Usage of /:   0.9% of 879.05GB   Users logged in:       0
  Memory usage: 1%                 IPv4 address for eno1.20: 10.20.0.11
 
Last login: never
ubuntu@gpu01:~$ sudo sssctl user-checks -s sshd mei
user: mei
action: acct
service: sshd
 
SSSD nss user lookup result:
 - user name: mei
 - user id: 20417
 - group id: 20000
 - gecos: Mei Quillmoor
 - home directory: /home/mei
 - shell: /bin/bash
 
SSSD InfoPipe user lookup result:
 - name: mei
 - uidNumber: 20417
 - gidNumber: 20000
 
testing pam_acct_mgmt
 
pam_acct_mgmt: Permission denied
 
PAM Environment:
 - no env -
ubuntu@gpu01:~$ exit
logout
Connection to 10.20.0.11 closed.
ops@mgmt01:~/server-infrastructure$ 
```

### 63. Metrics and dashboards
- Using Prometheus
  - Grafana for visualization

### 64. Lab: Prometheus, Grafana, and Gate 3
- Step 3.13 and Gate 3
  - Install Prometheus and look at what it scrapes out of the box (only itself).
  - Copy the reviewed config from Git, validate it before restarting, then restart.
  - Query the targets: which are up?
  - Tell Alertmanager who gets the alerts (the central log), and silence the four expected GPU-exporter alerts until step 5.1, with an end date.
  - Install Grafana from its repository, provision the data source, start it.
  - Open the Prometheus, Grafana and Monitoring screens.
```bash
ops@mgmt01:~/server-infrastructure$ ssh ubuntu@portal01.lab.internal
Welcome to Ubuntu 24.04.3 LTS (GNU/Linux 6.8.0-87-generic x86_64)
 
 * Documentation:  https://help.ubuntu.com
ubuntu@portal01:~$ sudo apt install -y prometheus prometheus-alertmanager
Reading package lists... Done
Building dependency tree... Done
Reading state information... Done
The following additional packages will be installed:
  prometheus-node-exporter prometheus-node-exporter-collectors
The following NEW packages will be installed:
  prometheus prometheus-alertmanager prometheus-node-exporter prometheus-node-exporter-collectors
0 upgraded, 4 newly installed, 0 to remove and 0 not upgraded.
Need to get 38.4 MB of archives.
Get:1 https://mirror.lab.internal/ubuntu noble-updates/universe amd64 prometheus amd64 2.45.3+ds-2ubuntu0.3 [16.9 MB]
Fetched 38.4 MB in 2s
Setting up prometheus ...
Setting up prometheus-alertmanager ...
Processing triggers for man-db (2.12.0-4build2) ...
Created symlink /etc/systemd/system/multi-user.target.wants/prometheus.service → /usr/lib/systemd/system/prometheus.service.
ubuntu@portal01:~$ systemctl status prometheus
● prometheus.service - Monitoring system and time series database
     Loaded: loaded (/usr/lib/systemd/system/prometheus.service; enabled; preset: enabled)
     Active: active (running) since 2026-11-10 07:09:40 UTC; 47s ago
   Main PID: 3120 (prometheus)
      Tasks: 12 (limit: 19053)
     Memory: 148.0M (peak: 178.0M)
        CPU: 7.120s
     CGroup: /system.slice/prometheus.service
             └─3120 /usr/bin/prometheus
 
Nov 10 07:09:40 portal01 systemd[1]: Started prometheus.service - Monitoring system and time series database.
Nov 10 07:09:40 portal01 prometheus[3120]: ts=2026-11-10T07:09:40.214Z caller=main.go:583 level=info msg="Starting Prometheus Server" mode=server version="(version=2.45.3+ds, branch=debian/sid, revision=2.45.3+ds-2ubuntu0.3)"
Nov 10 07:09:40 portal01 prometheus[3120]: ts=2026-11-10T07:09:40.214Z caller=web.go:562 level=info component=web msg="Start listening for connections" address=0.0.0.0:9090
Nov 10 07:09:40 portal01 prometheus[3120]: ts=2026-11-10T07:09:40.214Z caller=main.go:1231 level=info msg="Loading configuration file" filename=/etc/prometheus/prometheus.yml
Nov 10 07:09:40 portal01 prometheus[3120]: ts=2026-11-10T07:09:40.214Z caller=main.go:1268 level=info msg="Completed loading of configuration file" filename=/etc/prometheus/prometheus.yml totalDuration=1.412ms
Nov 10 07:09:40 portal01 prometheus[3120]: ts=2026-11-10T07:09:40.214Z caller=main.go:1011 level=info msg="Server is ready to receive web requests."
ubuntu@portal01:~$ curl -s localhost:9090/-/healthy
Prometheus Server is Healthy.
ubuntu@portal01:~$ promtool query instant http://localhost:9090 up
up{instance="localhost:9090", job="prometheus"} => 1 @[1794294641.487]
up{instance="localhost:9100", job="node"} => 1 @[1794294641.487]
ubuntu@portal01:~$ exit
logout
Connection to 10.30.0.60 closed.
ops@mgmt01:~/server-infrastructure$ cat files/prometheus/prometheus.yml
# Managed from Git: files/prometheus/prometheus.yml
global:
  scrape_interval: 15s
  evaluation_interval: 15s
 
rule_files:
  - /etc/prometheus/alerts.yml
 
alerting:
  alertmanagers:
    - static_configs:
        - targets: ['localhost:9093']
 
scrape_configs:
  - job_name: prometheus
    static_configs:
      - targets: ['localhost:9090']
 
  - job_name: node
    static_configs:
      - targets:
          - gpu01.lab.internal:9100
          - gpu02.lab.internal:9100
          - gpu03.lab.internal:9100
          - gpu04.lab.internal:9100
          - storage01.lab.internal:9100
          - portal01.lab.internal:9100
 
  - job_name: dcgm
    static_configs:
      - targets:
          - gpu01.lab.internal:9400
          - gpu02.lab.internal:9400
          - gpu03.lab.internal:9400
          - gpu04.lab.internal:9400
ops@mgmt01:~/server-infrastructure$ cat files/prometheus/alerts.yml
# Managed from Git: files/prometheus/alerts.yml
groups:
- name: cluster
  rules:
  - alert: TargetDown
    expr: up == 0
    for: 2m
    labels:
      severity: warning
    annotations:
      summary: "{{ $labels.instance }} is not answering scrapes"
  - alert: GPUTemperatureHigh
    expr: DCGM_FI_DEV_GPU_TEMP > 85
    for: 5m
    labels:
      severity: warning
    annotations:
      summary: "GPU {{ $labels.gpu }} on {{ $labels.instance }} is above 85 C"
  - alert: GPUXidError
    expr: DCGM_FI_DEV_XID_ERRORS > 0
    labels:
      severity: critical
    annotations:
      summary: "Xid {{ $value }} on {{ $labels.instance }} GPU {{ $labels.gpu }}"
  - alert: RootDiskFilling
    expr: node_filesystem_avail_bytes{mountpoint="/"} / node_filesystem_size_bytes{mountpoint="/"} < 0.15
    for: 10m
    labels:
      severity: warning
    annotations:
      summary: "Less than 15% free on / of {{ $labels.instance }}"
ops@mgmt01:~/server-infrastructure$ scp files/prometheus/prometheus.yml files/prometheus/alerts.yml files/prometheus/alertmanager.yml files/grafana/prometheus-ds.yaml files/grafana/dashboards.yaml ubuntu@portal01:/tmp/
prometheus.yml                               100% 821   1.7MB/s   00:00
alerts.yml                                   100% 923   1.9MB/s   00:00
alertmanager.yml                             100% 417   0.9MB/s   00:00
prometheus-ds.yaml                           100% 317   0.7MB/s   00:00
dashboards.yaml                              100% 298   0.6MB/s   00:00
ops@mgmt01:~/server-infrastructure$ ssh ubuntu@portal01.lab.internal
Welcome to Ubuntu 24.04.3 LTS (GNU/Linux 6.8.0-87-generic x86_64)
 
 * Documentation:  https://help.ubuntu.com
 
Last login: Tue Nov 10 06:41:12 2026 from 10.20.0.41
ubuntu@portal01:~$ sudo install -m 644 /tmp/prometheus.yml /etc/prometheus/prometheus.yml
ubuntu@portal01:~$ promtool check config /etc/prometheus/prometheus.yml
Checking /etc/prometheus/prometheus.yml
  FAILED: "/etc/prometheus/alerts.yml" does not point to an existing file
# ✓ PASS (negative test): refused as required. the config names a rule file that is not on the host yet; this is why you validate before restarting.
ubuntu@portal01:~$ sudo install -m 644 /tmp/alerts.yml /etc/prometheus/alerts.yml
ubuntu@portal01:~$ promtool check config /etc/prometheus/prometheus.yml
Checking /etc/prometheus/prometheus.yml
  SUCCESS: 1 rule files found
 SUCCESS: /etc/prometheus/prometheus.yml is valid prometheus config file syntax
 
Checking /etc/prometheus/alerts.yml
  SUCCESS: 4 rules found
 
# ✗ FAIL (negative test): this should have been refused. the config names a rule file that is not on the host yet; this is why you validate before restarting.
ubuntu@portal01:~$ sudo systemctl restart prometheus
ubuntu@portal01:~$ promtool query instant http://localhost:9090 up
up{instance="localhost:9090", job="prometheus"} => 1 @[1794294724.068]
up{instance="gpu01.lab.internal:9100", job="node"} => 1 @[1794294724.068]
up{instance="gpu02.lab.internal:9100", job="node"} => 1 @[1794294724.068]
up{instance="gpu03.lab.internal:9100", job="node"} => 1 @[1794294724.068]
up{instance="gpu04.lab.internal:9100", job="node"} => 1 @[1794294724.068]
up{instance="storage01.lab.internal:9100", job="node"} => 1 @[1794294724.068]
up{instance="portal01.lab.internal:9100", job="node"} => 1 @[1794294724.068]
up{instance="gpu01.lab.internal:9400", job="dcgm"} => 0 @[1794294724.068]
up{instance="gpu02.lab.internal:9400", job="dcgm"} => 0 @[1794294724.068]
up{instance="gpu03.lab.internal:9400", job="dcgm"} => 0 @[1794294724.068]
up{instance="gpu04.lab.internal:9400", job="dcgm"} => 0 @[1794294724.068]
ubuntu@portal01:~$ promtool query instant http://localhost:9090 'up == 0'
up{instance="gpu01.lab.internal:9400", job="dcgm"} => 0 @[1794294731.117]
up{instance="gpu02.lab.internal:9400", job="dcgm"} => 0 @[1794294731.117]
up{instance="gpu03.lab.internal:9400", job="dcgm"} => 0 @[1794294731.117]
up{instance="gpu04.lab.internal:9400", job="dcgm"} => 0 @[1794294731.117]
ubuntu@portal01:~$ sudo install -m 644 /tmp/alertmanager.yml /etc/prometheus/alertmanager.yml
ubuntu@portal01:~$ amtool check-config /etc/prometheus/alertmanager.yml
Checking '/etc/prometheus/alertmanager.yml'  SUCCESS
Found:
 - route
 - 0 inhibit rules
 - 1 receivers
 - 0 templates
 
ubuntu@portal01:~$ sudo systemctl restart prometheus-alertmanager
ubuntu@portal01:~$ amtool silence add --alertmanager.url=http://localhost:9093 --author=ops --end=2026-12-01T00:00:00Z --comment='No GPU exporter before step 5.1' alertname=TargetDown job=dcgm
e1807ce1-ef88-4a5b-a6be-8e41b4211786
ubuntu@portal01:~$ amtool silence query --alertmanager.url=http://localhost:9093
ID                                    Matchers                            Ends At                  Created By  Comment
e1807ce1-ef88-4a5b-a6be-8e41b4211786  alertname="TargetDown" job="dcgm"   2026-12-01 00:00:00 UTC  ops         No GPU exporter before step 5.1
ubuntu@portal01:~$ cat /etc/apt/sources.list.d/grafana.list
deb [signed-by=/etc/apt/keyrings/grafana.asc] https://mirror.lab.internal/grafana stable main
ubuntu@portal01:~$ sudo apt install -y grafana
Reading package lists... Done
Building dependency tree... Done
Reading state information... Done
The following additional packages will be installed:
  musl
The following NEW packages will be installed:
  grafana musl
0 upgraded, 2 newly installed, 0 to remove and 0 not upgraded.
Need to get 142 MB of archives.
Get:1 https://mirror.lab.internal/grafana stable/main amd64 grafana amd64 13.3.1 [142 MB]
Fetched 142 MB in 2s
Setting up grafana ...
Processing triggers for man-db (2.12.0-4build2) ...
### NOT starting on installation, please execute the following statements to configure grafana to start automatically using systemd
 sudo /bin/systemctl daemon-reload
 sudo /bin/systemctl enable grafana-server
### You can start grafana-server by executing
 sudo /bin/systemctl start grafana-server
ubuntu@portal01:~$ sudo install -m 640 -g grafana /tmp/prometheus-ds.yaml /etc/grafana/provisioning/datasources/prometheus.yaml
ubuntu@portal01:~$ sudo install -m 640 -g grafana /tmp/dashboards.yaml /etc/grafana/provisioning/dashboards/dashboards.yaml
ubuntu@portal01:~$ sudo systemctl daemon-reload
ubuntu@portal01:~$ sudo systemctl enable --now grafana-server
Synchronizing state of grafana-server.service with SysV service script with /usr/lib/systemd/systemd-sysv-install.
Executing: /usr/lib/systemd/systemd-sysv-install enable grafana-server
Created symlink /etc/systemd/system/multi-user.target.wants/grafana-server.service → /usr/lib/systemd/system/grafana-server.service.
ubuntu@portal01:~$ curl -s localhost:3000/api/health
{
  "commit": "4c1e2f9a",
  "database": "ok",
  "version": "13.3.1"
}
ubuntu@portal01:~$ sudo tail -n 3 /var/log/grafana/grafana.log
logger=migrator t=2026-11-10T07:14:20.000Z level=info msg="Starting DB migrations"
logger=provisioning.datasources t=2026-11-10T07:14:22.000Z level=info msg="inserting datasource from configuration" name=Prometheus uid=PBFA97CFB590B2093
logger=http.server t=2026-11-10T07:14:23.000Z level=info msg="HTTP Server Listen" address=[::]:3000 protocol=http subUrl= socket=
ubuntu@portal01:~$ sudo ss -tlnp
Netid State  Recv-Q Send-Q Local Address:Port  Peer Address:Port Process
tcp   LISTEN 0      128            0.0.0.0:22          0.0.0.0:* users:(("sshd",pid=812,fd=7))
tcp   LISTEN 0      4096               *:9090          0.0.0.0:* users:(("prometheus",pid=3120,fd=3))
tcp   LISTEN 0      4096               *:9093          0.0.0.0:* users:(("prometheus-alert",pid=3131,fd=6))
tcp   LISTEN 0      4096               *:9100          0.0.0.0:* users:(("prometheus-node",pid=3098,fd=4))
tcp   LISTEN 0      4096               *:3000          0.0.0.0:* users:(("grafana",pid=3410,fd=6))
ubuntu@portal01:~$ exit
logout
Connection to 10.30.0.60 closed.
ops@mgmt01:~/server-infrastructure$ 
```
- Read the seven items on the Gate 3 screen.
- Fix what fails in the step that owns it.
- Sign off when all pass.
- Gate 3: conditions to install workload software
  - Ansible baseline acceptance checklist · 7/7
    1. SSH hardened on every server
    2. Host firewall on, SSH from admin sources only
    3. Audit rules loaded and logs forwarded
    4. Admin access only through the automation account and sudo
    5. Time sync, package baseline and patch policy
    6. Configuration comes from Git and a second run changes nothing
    7. Recovery path tested

### 65. Section 6 recap: one state, one identity, one view

### Quiz 6: Section 6 quiz: configuration, identity and monitoring

## Section 7: GPU driver, containers, Slurm and storage

### 66. The GPU driver under Secure Boot
- Look before you install
  - lspci: GPUs on the bus
  - mokutil: secure boot on?
  - uname -r: kernel version
- Two ways to a signed driver
  - Distrubutio signed
    - Prebuilt + key trusted
  - Built on site
    - Your own key + enroll at console
- **Do not disable secure boot**

### 67. Lab: probe gpu01, install the driver, roll it out
- Steps 4.1 - 4.3
  - Log in to gpu01.
  - List the NVIDIA devices, the Secure Boot state and the kernel.
  - Confirm there is no driver yet.
```bash
ops@mgmt01:~/server-infrastructure$ ssh ubuntu@10.20.0.11
Welcome to Ubuntu 24.04.3 LTS (GNU/Linux 6.8.0-87-generic x86_64)
 
 * Documentation:  https://help.ubuntu.com
 
  System information as of Tue, 10 Nov 2026 07:15:02 UTC
 
  System load:  0.08               Processes:             612
  Usage of /:   0.9% of 879.05GB   Users logged in:       0
  Memory usage: 1%                 IPv4 address for eno1.20: 10.20.0.11
 
Last login: never
ubuntu@gpu01:~$ lspci | grep -i nvidia
31:00.0 Ethernet controller: NVIDIA Networking MT2892 Family [ConnectX-6 Dx]
31:00.1 Ethernet controller: NVIDIA Networking MT2892 Family [ConnectX-6 Dx]
17:00.0 3D controller: NVIDIA Corporation AD102GL [L40S] (rev a1)
65:00.0 3D controller: NVIDIA Corporation AD102GL [L40S] (rev a1)
b1:00.0 3D controller: NVIDIA Corporation AD102GL [L40S] (rev a1)
ca:00.0 3D controller: NVIDIA Corporation AD102GL [L40S] (rev a1)
ubuntu@gpu01:~$ mokutil --sb-state
SecureBoot enabled
ubuntu@gpu01:~$ uname -r
6.8.0-87-generic
ubuntu@gpu01:~$ nvidia-smi # no driver-yet
nvidia-smi: command not found
ubuntu@gpu01:~$ exit
logout
Connection to 10.20.0.11 closed.
```
- Read the approval variable and the play.
- Run it on gpu01.
- Look at nvidia-smi and the kernel log.
```bash
ops@mgmt01:~/server-infrastructure$ cd ~/server-infrastructure
ops@mgmt01:~/server-infrastructure$ cat group_vars/gpu.yml
---
# Set to true only after the repository signature, the pinned branch and the
# kernel / driver / CUDA compatibility matrix were reviewed (change CHG-2026-1107).
nvidia_repo_approved: true
nvidia_driver_branch: "570"
expected_gpu_count: 4
ops@mgmt01:~/server-infrastructure$ cat playbooks/gpu-driver.yml
---
- name: Install approved GPU driver
  hosts: compute
  become: true
  serial: 1
 
  pre_tasks:
    - name: Require approved NVIDIA repository
      ansible.builtin.assert:
        that:
          - nvidia_repo_approved | default(false) | bool
 
  tasks:
    - name: Install the signed open driver and its prebuilt module
      ansible.builtin.apt:
        name:
          - "nvidia-driver-{{ nvidia_driver_branch }}-open"
          - "linux-modules-nvidia-{{ nvidia_driver_branch }}-open-{{ ansible_kernel }}"
        state: present
      register: driver_install
 
    - name: Hold the kernel, the driver module and the driver
      ansible.builtin.dpkg_selections:
        name: "{{ item }}"
        selection: hold
      loop:
        - "linux-image-{{ ansible_kernel }}"
        - "linux-modules-nvidia-{{ nvidia_driver_branch }}-open-{{ ansible_kernel }}"
        - "nvidia-driver-{{ nvidia_driver_branch }}-open"
 
    - name: Reboot if driver changed
      ansible.builtin.reboot:
        reboot_timeout: 600
      when: driver_install.changed
 
    - name: Query installed GPUs
      ansible.builtin.command: nvidia-smi -L
      register: gpu_probe
      changed_when: false
 
    - name: Verify expected GPU count
      ansible.builtin.assert:
        that:
          - gpu_probe.stdout_lines | length == expected_gpu_count
ops@mgmt01:~/server-infrastructure$ ansible-playbook -i inventories/production.ini playbooks/gpu-driver.yml --limit gpu01
 
PLAY [Install approved GPU driver] *********************************************
 
TASK [Gathering Facts] *********************************************************
ok: [gpu01]
 
TASK [Require approved NVIDIA repository] **************************************
ok: [gpu01] => {
    "changed": false,
    "msg": "All assertions passed"
}
 
TASK [Install the signed open driver and its prebuilt module] ******************
changed: [gpu01]
 
TASK [Hold the kernel, the driver module and the driver] ***********************
changed: [gpu01]
 
TASK [Reboot if driver changed] ************************************************
changed: [gpu01]
 
TASK [Query installed GPUs] ****************************************************
ok: [gpu01]
 
TASK [Verify expected GPU count] ***********************************************
ok: [gpu01]
 
PLAY RECAP *********************************************************************
gpu01                      : ok=7    changed=3    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
 
ops@mgmt01:~/server-infrastructure$ ansible -i inventories/production.ini gpu01 -m ansible.builtin.command -a "nvidia-smi"
gpu01 | CHANGED | rc=0 >>
Tue Nov 10 07:18:03 2026
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 570.195.03             Driver Version: 570.195.03     CUDA Version: 12.8     |
|-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA L40S                    Off |   00000000:17:00.0 Off |                    0 |
| N/A   31C    P8             33W /  350W |       1MiB /  46068MiB |      0%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+
|   1  NVIDIA L40S                    Off |   00000000:65:00.0 Off |                    0 |
| N/A   32C    P8             34W /  350W |       1MiB /  46068MiB |      0%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+
|   2  NVIDIA L40S                    Off |   00000000:B1:00.0 Off |                    0 |
| N/A   33C    P8             35W /  350W |       1MiB /  46068MiB |      0%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+
|   3  NVIDIA L40S                    Off |   00000000:CA:00.0 Off |                    0 |
| N/A   34C    P8             36W /  350W |       1MiB /  46068MiB |      0%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+
 
+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|  No running processes found                                                             |
+-----------------------------------------------------------------------------------------+
ops@mgmt01:~/server-infrastructure$ ansible -i inventories/production.ini gpu01 -m ansible.builtin.command -a "nvidia-smi -L"
gpu01 | CHANGED | rc=0 >>
GPU 0: NVIDIA L40S (UUID: GPU-75b95685-824e-5620-79da-12ff2afa8452)
GPU 1: NVIDIA L40S (UUID: GPU-aab4fcfc-b908-342b-fed5-bb8ea6e20d95)
GPU 2: NVIDIA L40S (UUID: GPU-0bc20997-14da-9a0a-6fe2-c1e1332b71cc)
GPU 3: NVIDIA L40S (UUID: GPU-40bdb00e-4b94-7815-f4de-6a70af12fb0f)
ops@mgmt01:~/server-infrastructure$ ansible -i inventories/production.ini gpu01 -b -m ansible.builtin.shell -a "journalctl -k -b | grep -Ei 'NVRM|Xid'"
gpu01 | CHANGED | rc=0 >>
Nov 10 07:17:57 gpu01 kernel: NVRM: loading NVIDIA UNIX Open Kernel Module for x86_64  570.195.03  Release Build
```
- Run the play on all compute nodes.
- List the GPUs across the fleet.
```bash
ops@mgmt01:~/server-infrastructure$ cd ~/server-infrastructure
ops@mgmt01:~/server-infrastructure$ ansible-playbook -i inventories/production.ini playbooks/gpu-driver.yml
 
PLAY [Install approved GPU driver] *********************************************
 
TASK [Gathering Facts] *********************************************************
ok: [gpu01]
 
TASK [Require approved NVIDIA repository] **************************************
ok: [gpu01] => {
    "changed": false,
    "msg": "All assertions passed"
}
 
TASK [Install the signed open driver and its prebuilt module] ******************
ok: [gpu01]
 
TASK [Hold the kernel, the driver module and the driver] ***********************
ok: [gpu01]
 
TASK [Reboot if driver changed] ************************************************
ok: [gpu01]
 
TASK [Query installed GPUs] ****************************************************
ok: [gpu01]
 
TASK [Verify expected GPU count] ***********************************************
ok: [gpu01]
 
PLAY [Install approved GPU driver] *********************************************
 
TASK [Gathering Facts] *********************************************************
ok: [gpu02]
 
TASK [Require approved NVIDIA repository] **************************************
ok: [gpu02] => {
    "changed": false,
    "msg": "All assertions passed"
}
 
TASK [Install the signed open driver and its prebuilt module] ******************
changed: [gpu02]
 
TASK [Hold the kernel, the driver module and the driver] ***********************
changed: [gpu02]
 
TASK [Reboot if driver changed] ************************************************
changed: [gpu02]
 
TASK [Query installed GPUs] ****************************************************
ok: [gpu02]
 
TASK [Verify expected GPU count] ***********************************************
ok: [gpu02]
 
PLAY [Install approved GPU driver] *********************************************
 
TASK [Gathering Facts] *********************************************************
ok: [gpu03]
 
TASK [Require approved NVIDIA repository] **************************************
ok: [gpu03] => {
    "changed": false,
    "msg": "All assertions passed"
}
 
TASK [Install the signed open driver and its prebuilt module] ******************
changed: [gpu03]
 
TASK [Hold the kernel, the driver module and the driver] ***********************
changed: [gpu03]
 
TASK [Reboot if driver changed] ************************************************
changed: [gpu03]
 
TASK [Query installed GPUs] ****************************************************
ok: [gpu03]
 
TASK [Verify expected GPU count] ***********************************************
ok: [gpu03]
 
PLAY [Install approved GPU driver] *********************************************
 
TASK [Gathering Facts] *********************************************************
ok: [gpu04]
 
TASK [Require approved NVIDIA repository] **************************************
ok: [gpu04] => {
    "changed": false,
    "msg": "All assertions passed"
}
 
TASK [Install the signed open driver and its prebuilt module] ******************
changed: [gpu04]
 
TASK [Hold the kernel, the driver module and the driver] ***********************
changed: [gpu04]
 
TASK [Reboot if driver changed] ************************************************
changed: [gpu04]
 
TASK [Query installed GPUs] ****************************************************
ok: [gpu04]
 
TASK [Verify expected GPU count] ***********************************************
ok: [gpu04]
 
PLAY RECAP *********************************************************************
gpu01                      : ok=7    changed=0    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
gpu02                      : ok=7    changed=3    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
gpu03                      : ok=7    changed=3    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
gpu04                      : ok=7    changed=3    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
 
ops@mgmt01:~/server-infrastructure$ ansible -i inventories/production.ini compute -m ansible.builtin.command -a "nvidia-smi -L"
gpu01 | CHANGED | rc=0 >>
GPU 0: NVIDIA L40S (UUID: GPU-75b95685-824e-5620-79da-12ff2afa8452)
GPU 1: NVIDIA L40S (UUID: GPU-aab4fcfc-b908-342b-fed5-bb8ea6e20d95)
GPU 2: NVIDIA L40S (UUID: GPU-0bc20997-14da-9a0a-6fe2-c1e1332b71cc)
GPU 3: NVIDIA L40S (UUID: GPU-40bdb00e-4b94-7815-f4de-6a70af12fb0f)
gpu02 | CHANGED | rc=0 >>
GPU 0: NVIDIA L40S (UUID: GPU-31ae4077-7b96-a36a-7d8b-7bc145ac222c)
GPU 1: NVIDIA L40S (UUID: GPU-66a9e6ee-b250-8175-0287-2450c193ab6f)
GPU 2: NVIDIA L40S (UUID: GPU-9ba58d65-e90a-5f80-8782-ccdf3d7b34b2)
GPU 3: NVIDIA L40S (UUID: GPU-d0a133dc-1fc4-3d8b-0c7e-756eb962bdf5)
gpu03 | CHANGED | rc=0 >>
GPU 0: NVIDIA L40S (UUID: GPU-ab0ac953-e14d-3e96-90f0-e4fdf09c6238)
GPU 1: NVIDIA L40S (UUID: GPU-e0066fca-1807-1ca1-15ec-8d8c6c83eb7b)
GPU 2: NVIDIA L40S (UUID: GPU-15021641-4ec0-faac-9ae8-361be86b74be)
GPU 3: NVIDIA L40S (UUID: GPU-49fdbcb8-857a-d8b7-1fe3-deaa6452fe01)
gpu04 | CHANGED | rc=0 >>
GPU 0: NVIDIA L40S (UUID: GPU-ad87a669-58e1-3cb4-6ba2-c0835931ec06)
GPU 1: NVIDIA L40S (UUID: GPU-e2834ce0-8f9b-1abf-f09e-6912d5197549)
GPU 2: NVIDIA L40S (UUID: GPU-4390597b-eb6d-809e-61ab-6f656162d980)
GPU 3: NVIDIA L40S (UUID: GPU-788bfff2-2227-5ea9-e6a7-17f4dd4a62c3)
```
<img src="./part67.png" height="400">


### 68. Containers that can see a GPU
- Who may start a container
  - Never allow researchers work as runtime group
  - Allow scheduler to handle the Apptainer for a job, as the user, no daemon
  - containerd must be used by admin for tests only
- Two tests, two answers
  - Internal registry runs test1 on exactly one GPU then must pass
  - Public registry runs test2 and this must FAIL
- Apptainer: a separate container platform other than docker
  - Can use offline docker images
  - No root privileges required
  - Single `.sif` file

### 69. Lab: a container runtime, and one GPU inside
- Step 4.4
  - Run the runtime play on the compute nodes.
  - Start a test container with one GPU from the internal registry.
  - Try an image from the Internet and see it refused.
```bash
ops@mgmt01:~/server-infrastructure$ cd ~/server-infrastructure
ops@mgmt01:~/server-infrastructure$ ansible-playbook -i inventories/production.ini playbooks/container-runtime.yml
 
PLAY [Container runtime with GPU support] **************************************
 
TASK [Gathering Facts] *********************************************************
ok: [gpu01]
 
TASK [Install containerd] ******************************************************
changed: [gpu01]
 
TASK [Install NVIDIA Container Toolkit] ****************************************
changed: [gpu01]
 
TASK [Configure the NVIDIA runtime for containerd] *****************************
changed: [gpu01]
 
RUNNING HANDLER [Restart containerd] *******************************************
changed: [gpu01]
 
TASK [Check that no docker group exists] ***************************************
ok: [gpu01]
 
PLAY [Container runtime with GPU support] **************************************
 
TASK [Gathering Facts] *********************************************************
ok: [gpu02]
 
TASK [Install containerd] ******************************************************
changed: [gpu02]
 
TASK [Install NVIDIA Container Toolkit] ****************************************
changed: [gpu02]
 
TASK [Configure the NVIDIA runtime for containerd] *****************************
changed: [gpu02]
 
RUNNING HANDLER [Restart containerd] *******************************************
changed: [gpu02]
 
TASK [Check that no docker group exists] ***************************************
ok: [gpu02]
 
PLAY [Container runtime with GPU support] **************************************
 
TASK [Gathering Facts] *********************************************************
ok: [gpu03]
 
TASK [Install containerd] ******************************************************
changed: [gpu03]
 
TASK [Install NVIDIA Container Toolkit] ****************************************
changed: [gpu03]
 
TASK [Configure the NVIDIA runtime for containerd] *****************************
changed: [gpu03]
 
RUNNING HANDLER [Restart containerd] *******************************************
changed: [gpu03]
 
TASK [Check that no docker group exists] ***************************************
ok: [gpu03]
 
PLAY [Container runtime with GPU support] **************************************
 
TASK [Gathering Facts] *********************************************************
ok: [gpu04]
 
TASK [Install containerd] ******************************************************
changed: [gpu04]
 
TASK [Install NVIDIA Container Toolkit] ****************************************
changed: [gpu04]
 
TASK [Configure the NVIDIA runtime for containerd] *****************************
changed: [gpu04]
 
RUNNING HANDLER [Restart containerd] *******************************************
changed: [gpu04]
 
TASK [Check that no docker group exists] ***************************************
ok: [gpu04]
 
PLAY RECAP *********************************************************************
gpu01                      : ok=6    changed=4    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
gpu02                      : ok=6    changed=4    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
gpu03                      : ok=6    changed=4    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
gpu04                      : ok=6    changed=4    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
 
ops@mgmt01:~/server-infrastructure$ ansible -i inventories/production.ini gpu01 -b -m ansible.builtin.command -a "ctr run --rm --gpus 0 registry.lab.internal/nvidia/cuda:12.6.2-base-ubuntu24.04 smoke nvidia-smi -L" # test1 with internal registry - passes
gpu01 | CHANGED | rc=0 >>
GPU 0: NVIDIA L40S (UUID: GPU-75b95685-824e-5620-79da-12ff2afa8452)
ops@mgmt01:~/server-infrastructure$ ansible -i inventories/production.ini gpu01 -b -m ansible.builtin.command -a "ctr run --rm docker.io/nvidia/cuda:12.6.2-base-ubuntu24.04 smoke nvidia-smi -L" # test2 with public registry - fails
gpu01 | FAILED | rc=1 >>
ctr: failed to resolve reference "docker.io/nvidia/cuda:12.6.2-base-ubuntu24.04": failed to do request: Head "https://registry-1.docker.io/v2/nvidia/cuda/manifests/12.6.2-base-ubuntu24.04": dial tcp: lookup registry-1.docker.io on 10.20.0.53:53: no such host
```

### 70. Slurm: the controller, the nodes, the first job
- Slurm components
  - Submit host: srun, sbatch
  - slurmctld on mgmt01
  - slurmd on each node
- Three files
  - slurm.conf: nodes, cores, memory
  - gres.conf: find the GPUs automatically
  - cgroup.conf: cores, memory, devices  
- Partition: a named groiup of nodes, its own rules
- Test it as a researcher, not admin

### 71. Lab: install Slurm, then run the first jobs as Mei
- Step 4.5 & 4.6
  - Read slurm.conf, gres.conf and cgroup.conf.
  - Install the controller, then the compute daemons.
  - Check node state and what the scheduler believes each node has.
```bash
ops@mgmt01:~/server-infrastructure$ cd ~/server-infrastructure
ops@mgmt01:~/server-infrastructure$ cat files/slurm/slurm.conf
ClusterName=quill
SlurmctldHost=mgmt01(10.20.0.41)
AuthType=auth/munge
ProctrackType=proctrack/cgroup
TaskPlugin=task/cgroup,task/affinity
SelectType=select/cons_tres
SelectTypeParameters=CR_Core_Memory
GresTypes=gpu
AccountingStorageType=accounting_storage/slurmdbd
AccountingStorageEnforce=associations,limits,qos
PriorityType=priority/multifactor
PriorityWeightAge=1000
PriorityWeightFairshare=10000
PriorityWeightJobSize=1000
PriorityWeightPartition=10000
PriorityWeightQOS=0
JobAcctGatherType=jobacct_gather/cgroup
SrunPortRange=60001-63000
Prolog=/etc/slurm/prolog.d/*
Epilog=/etc/slurm/epilog.d/*
ReturnToService=0
 
NodeName=gpu[01-04] CPUs=64 Boards=1 SocketsPerBoard=2 CoresPerSocket=32 ThreadsPerCore=1 RealMemory=515000 Gres=gpu:l40s:4
PartitionName=gpu Nodes=gpu[01-04] Default=YES MaxNodes=1 MaxTime=2-00:00:00 PriorityJobFactor=1 State=UP
ops@mgmt01:~/server-infrastructure$ cat files/slurm/gres.conf files/slurm/cgroup.conf
AutoDetect=nvml
ConstrainCores=yes
ConstrainRAMSpace=yes
ConstrainDevices=yes
ops@mgmt01:~/server-infrastructure$ ansible-playbook -i inventories/production.ini playbooks/slurm-controller.yml
 
PLAY [Slurm controller and accounting] *****************************************
 
TASK [Gathering Facts] *********************************************************
ok: [localhost]
 
TASK [Install slurmctld and munge] *********************************************
changed: [localhost]
 
TASK [Generate the MUNGE key once] *********************************************
changed: [localhost]
 
TASK [Deploy slurm.conf, gres.conf and cgroup.conf] ****************************
changed: [localhost]
 
TASK [Start slurmctld] *********************************************************
changed: [localhost]
 
PLAY RECAP *********************************************************************
localhost                  : ok=5    changed=4    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
 
ops@mgmt01:~/server-infrastructure$ ansible-playbook -i inventories/production.ini playbooks/slurm-nodes.yml
 
PLAY [Slurm compute daemon] ****************************************************
 
TASK [Gathering Facts] *********************************************************
ok: [gpu01]
 
TASK [Install slurmd, munge and apptainer] *************************************
changed: [gpu01]
 
TASK [Copy the MUNGE key] ******************************************************
changed: [gpu01]
 
TASK [Deploy slurm.conf, gres.conf and cgroup.conf] ****************************
changed: [gpu01]
 
TASK [Start munge and slurmd] **************************************************
changed: [gpu01]
 
TASK [Open slurmd's port to the controller and the researcher network] *********
changed: [gpu01]
 
PLAY [Slurm compute daemon] ****************************************************
 
TASK [Gathering Facts] *********************************************************
ok: [gpu02]
 
TASK [Install slurmd, munge and apptainer] *************************************
changed: [gpu02]
 
TASK [Copy the MUNGE key] ******************************************************
changed: [gpu02]
 
TASK [Deploy slurm.conf, gres.conf and cgroup.conf] ****************************
changed: [gpu02]
 
TASK [Start munge and slurmd] **************************************************
changed: [gpu02]
 
TASK [Open slurmd's port to the controller and the researcher network] *********
changed: [gpu02]
 
PLAY [Slurm compute daemon] ****************************************************
 
TASK [Gathering Facts] *********************************************************
ok: [gpu03]
 
TASK [Install slurmd, munge and apptainer] *************************************
changed: [gpu03]
 
TASK [Copy the MUNGE key] ******************************************************
changed: [gpu03]
 
TASK [Deploy slurm.conf, gres.conf and cgroup.conf] ****************************
changed: [gpu03]
 
TASK [Start munge and slurmd] **************************************************
changed: [gpu03]
 
TASK [Open slurmd's port to the controller and the researcher network] *********
changed: [gpu03]
 
PLAY [Slurm compute daemon] ****************************************************
 
TASK [Gathering Facts] *********************************************************
ok: [gpu04]
 
TASK [Install slurmd, munge and apptainer] *************************************
changed: [gpu04]
 
TASK [Copy the MUNGE key] ******************************************************
changed: [gpu04]
 
TASK [Deploy slurm.conf, gres.conf and cgroup.conf] ****************************
changed: [gpu04]
 
TASK [Start munge and slurmd] **************************************************
changed: [gpu04]
 
TASK [Open slurmd's port to the controller and the researcher network] *********
changed: [gpu04]
 
PLAY RECAP *********************************************************************
gpu01                      : ok=6    changed=5    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
gpu02                      : ok=6    changed=5    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
gpu03                      : ok=6    changed=5    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
gpu04                      : ok=6    changed=5    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
 
ops@mgmt01:~/server-infrastructure$ sinfo
PARTITION AVAIL  TIMELIMIT  NODES  STATE NODELIST
gpu*         up 2-00:00:00      4   idle gpu[01-04]
ops@mgmt01:~/server-infrastructure$ scontrol show node gpu01 | grep -E "State|Gres|CfgTRES"
   Gres=gpu:l40s:4
   State=IDLE ThreadsPerCore=1 TmpDisk=0 Weight=1 Owner=N/A MCS_label=N/A
   CfgTRES=cpu=64,mem=515000M,billing=64,gres/gpu=4
```
- From the researcher workstation, look at the partition.
- Ask for one GPU and list what the job sees.
- Ask for five GPUs on one node.
```bash
# From research workstation
mei@ws-research01:~$ sinfo
PARTITION AVAIL  TIMELIMIT  NODES  STATE NODELIST
gpu*         up 2-00:00:00      4   idle gpu[01-04]
mei@ws-research01:~$ srun --gres=gpu:1 -c 2 --mem=4G --time=00:05:00 nvidia-smi -L
GPU 0: NVIDIA L40S (UUID: GPU-75b95685-824e-5620-79da-12ff2afa8452)
mei@ws-research01:~$ srun --gres=gpu:1 -c 2 hostname
gpu01
mei@ws-research01:~$ srun --gres=gpu:5 nvidia-smi -L # must fail as no node has more than 4 gpus
srun: error: Unable to allocate resources: Requested node configuration is not available
mei@ws-research01:~$ ssh mei@10.20.0.11 # cannot land on gpu node. Must go through job scheduler
ssh: connect to host 10.20.0.11 port 22: Connection timed out
```

### 72. Data disks: a pool for shared data, scratch for speed
- Three layouts
  - RAID1 mirror: OS
  - RAID0 stripe: /scratch
  - RAIDZ2: parity worked out
- zfs: block + checksum  
  - /scratch doesn't need zfs

### 73. Lab: scratch on the GPU nodes, a ZFS pool on storage01
- Step 4.7 & 4.8
  - Read the play: note that members are picked by serial number and that it refuses a disk that already holds data.
  - Dry run, then real run on the canary gpu01.
  - On gpu01 read the result five ways: identity, tree, kernel view, array detail, mount.
  - Roll out to every server and look at the pool on storage01.
```bash
ops@mgmt01:~/server-infrastructure$ cd ~/server-infrastructure
ops@mgmt01:~/server-infrastructure$ cat playbooks/data-disks.yml
---
- name: Data disks (scratch arrays on GPU nodes, ZFS pool on storage01)
  hosts: all
  become: true
  serial: 1
 
  vars:
    # Members are chosen by serial number, never by a name like /dev/nvme0n1:
    # kernel names can change between boots, /dev/disk/by-id/ names cannot.
    members: "{{ ansible_facts.devices | dict2items | selectattr('value.model', 'equalto', 'RS Enterprise NVMe RI U.2 3.84TB') | map(attribute='value.links.ids') | map('first') | list }}"
 
  tasks:
    - name: Install mdadm, xfsprogs and smartmontools
      ansible.builtin.apt:
        name: [mdadm, xfsprogs, smartmontools]
        state: present
      when: "'compute' in group_names"
 
    - name: Install zfsutils-linux and smartmontools
      ansible.builtin.apt:
        name: [zfsutils-linux, smartmontools]
        state: present
      when: "'storage' in group_names"
 
    - name: Refuse to touch a disk that already holds a signature
      ansible.builtin.command: wipefs --noheadings --no-act /dev/disk/by-id/{{ item }}
      loop: "{{ members }}"
      register: sig
      changed_when: false
      failed_when: sig.stdout | length > 0 and not data_array_exists
 
    # ---- storage01: one ZFS pool, double parity ----
    - name: "Create the pool tank: RAIDZ2 over the 12 data drives (survives two failures)"
      ansible.builtin.command: >
        zpool create -o ashift=12
        -O compression=lz4 -O atime=off -O xattr=sa -O acltype=posix -O mountpoint=none
        tank raidz2 {{ members | map('regex_replace', '^', '/dev/disk/by-id/') | join(' ') }}
      args:
        creates: /proc/spl/kstat/zfs/tank
      when: "'storage' in group_names"
 
    - name: Create datasets research, models and datasets
      community.general.zfs:
        name: "tank/{{ item.name }}"
        state: present
        extra_zfs_properties:
          mountpoint: "/{{ item.name }}"
          recordsize: "{{ item.recordsize }}"
      loop:
        - { name: research, recordsize: 128K }   # many small and medium files
        - { name: models, recordsize: 1M }       # few very large files, read whole
        - { name: datasets, recordsize: 1M }
      when: "'storage' in group_names"
 
    - name: Send pool events by mail (zed) and keep the monthly scrub
      ansible.builtin.lineinfile:
        path: /etc/zfs/zed.d/zed.rc
        regexp: "^#?ZED_EMAIL_ADDR="
        line: 'ZED_EMAIL_ADDR="storage-alerts@lab.internal"'
      when: "'storage' in group_names"
 
    # ---- GPU nodes: striped scratch, no protection ----
    - name: Create RAID0 scratch over the 8 local drives (speed, no protection)
      ansible.builtin.command: >
        mdadm --create /dev/md1 --level=0 --raid-devices=8 --name=scratch
        {{ members | map('regex_replace', '^', '/dev/disk/by-id/') | join(' ') }}
      args:
        creates: /dev/md1
      when: "'compute' in group_names"
 
    - name: Make an XFS filesystem
      community.general.filesystem:
        fstype: xfs
        dev: /dev/md1
      when: "'compute' in group_names"
 
    - name: Mount by filesystem UUID and record it in fstab
      ansible.posix.mount:
        path: /scratch
        src: "UUID={{ scratch_uuid }}"
        fstype: xfs
        opts: noatime,nodev,nosuid,nofail,x-systemd.device-timeout=30
        state: mounted
      when: "'compute' in group_names"
 
    - name: Save the array definition and rebuild the initramfs
      ansible.builtin.shell: mdadm --detail --scan > /etc/mdadm/mdadm.conf && update-initramfs -u
      when: "'compute' in group_names"
 
    - name: Per-job scratch directory (Slurm prolog creates it, epilog deletes it)
      ansible.builtin.copy:
        src: "files/slurm/{{ item }}"
        dest: "/etc/slurm/{{ item }}"
        mode: "0755"
      loop:
        - prolog.d/10-scratch.sh
        - epilog.d/90-scratch.sh
      when: "'compute' in group_names"
ops@mgmt01:~/server-infrastructure$ ansible-playbook -i inventories/production.ini playbooks/data-disks.yml --limit gpu01 --check
 
PLAY [Data disks (scratch arrays on GPU nodes, ZFS pool on storage01)] *********
 
TASK [Gathering Facts] *********************************************************
ok: [gpu01]
 
TASK [Install mdadm, xfsprogs and smartmontools] *******************************
changed: [gpu01]
 
TASK [Install zfsutils-linux and smartmontools] ********************************
skipping: [gpu01]
 
TASK [Refuse to touch a disk that already holds a signature] *******************
ok: [gpu01]
 
TASK [Create the pool tank: RAIDZ2 over the 12 data drives (survives two failures)] ***
skipping: [gpu01]
 
TASK [Create datasets research, models and datasets] ***************************
skipping: [gpu01]
 
TASK [Send pool events by mail (zed) and keep the monthly scrub] ***************
skipping: [gpu01]
 
TASK [Create RAID0 scratch over the 8 local drives (speed, no protection)] *****
changed: [gpu01]
 
TASK [Make an XFS filesystem] **************************************************
changed: [gpu01]
 
TASK [Mount by filesystem UUID and record it in fstab] *************************
changed: [gpu01]
 
TASK [Save the array definition and rebuild the initramfs] *********************
changed: [gpu01]
 
TASK [Per-job scratch directory (Slurm prolog creates it, epilog deletes it)] ***
changed: [gpu01]
 
PLAY RECAP *********************************************************************
gpu01                      : ok=8    changed=6    unreachable=0    failed=0    skipped=4    rescued=0    ignored=0
 
ops@mgmt01:~/server-infrastructure$ ansible-playbook -i inventories/production.ini playbooks/data-disks.yml --limit gpu01
 
PLAY [Data disks (scratch arrays on GPU nodes, ZFS pool on storage01)] *********
 
TASK [Gathering Facts] *********************************************************
ok: [gpu01]
 
TASK [Install mdadm, xfsprogs and smartmontools] *******************************
changed: [gpu01]
 
TASK [Install zfsutils-linux and smartmontools] ********************************
skipping: [gpu01]
 
TASK [Refuse to touch a disk that already holds a signature] *******************
ok: [gpu01]
 
TASK [Create the pool tank: RAIDZ2 over the 12 data drives (survives two failures)] ***
skipping: [gpu01]
 
TASK [Create datasets research, models and datasets] ***************************
skipping: [gpu01]
 
TASK [Send pool events by mail (zed) and keep the monthly scrub] ***************
skipping: [gpu01]
 
TASK [Create RAID0 scratch over the 8 local drives (speed, no protection)] *****
changed: [gpu01]
 
TASK [Make an XFS filesystem] **************************************************
changed: [gpu01]
 
TASK [Mount by filesystem UUID and record it in fstab] *************************
changed: [gpu01]
 
TASK [Save the array definition and rebuild the initramfs] *********************
changed: [gpu01]
 
TASK [Per-job scratch directory (Slurm prolog creates it, epilog deletes it)] ***
changed: [gpu01]
 
PLAY RECAP *********************************************************************
gpu01                      : ok=8    changed=6    unreachable=0    failed=0    skipped=4    rescued=0    ignored=0
 
ops@mgmt01:~/server-infrastructure$ ssh ubuntu@10.20.0.11
Welcome to Ubuntu 24.04.3 LTS (GNU/Linux 6.8.0-87-generic x86_64)
 
 * Documentation:  https://help.ubuntu.com
 
  System information as of Tue, 10 Nov 2026 07:46:33 UTC
 
  System load:  0.08               Processes:             612
  Usage of /:   0.9% of 879.05GB   Users logged in:       0
  Memory usage: 1%                 IPv4 address for eno1.20: 10.20.0.11
 
Last login: never
ubuntu@gpu01:~$ lsblk -o NAME,MODEL,SERIAL,SIZE,TYPE
NAME    MODEL                             SERIAL           SIZE TYPE
sda     RS Boot SSD M.2 960GB             J7K2QX3S124B7  894.3G disk
sdb     RS Boot SSD M.2 960GB             J7K2QX3S224B7  894.3G disk
nvme0n1 RS Enterprise NVMe RI U.2 3.84TB PHAXJ7K001A3P8   3.5T disk
nvme1n1 RS Enterprise NVMe RI U.2 3.84TB PHAXJ7K002A3P8   3.5T disk
nvme2n1 RS Enterprise NVMe RI U.2 3.84TB PHAXJ7K003A3P8   3.5T disk
nvme3n1 RS Enterprise NVMe RI U.2 3.84TB PHAXJ7K004A3P8   3.5T disk
nvme4n1 RS Enterprise NVMe RI U.2 3.84TB PHAXJ7K005A3P8   3.5T disk
nvme5n1 RS Enterprise NVMe RI U.2 3.84TB PHAXJ7K006A3P8   3.5T disk
nvme6n1 RS Enterprise NVMe RI U.2 3.84TB PHAXJ7K007A3P8   3.5T disk
nvme7n1 RS Enterprise NVMe RI U.2 3.84TB PHAXJ7K008A3P8   3.5T disk
ubuntu@gpu01:~$ lsblk
NAME        SIZE TYPE  FSTYPE            MOUNTPOINTS
sda       894.3G disk
├─sda1      512M part  vfat              /boot/efi
└─sda2    893.8G part  linux_raid_member
  └─md0   893.6G raid1 ext4              /
sdb       894.3G disk
├─sdb1      512M part  vfat
└─sdb2    893.8G part  linux_raid_member
  └─md0   893.6G raid1 ext4              /
nvme0n1     3.5T disk  linux_raid_member
└─md1      27.9T raid0 xfs               /scratch
nvme1n1     3.5T disk  linux_raid_member
└─md1      27.9T raid0 xfs               /scratch
nvme2n1     3.5T disk  linux_raid_member
└─md1      27.9T raid0 xfs               /scratch
nvme3n1     3.5T disk  linux_raid_member
└─md1      27.9T raid0 xfs               /scratch
nvme4n1     3.5T disk  linux_raid_member
└─md1      27.9T raid0 xfs               /scratch
nvme5n1     3.5T disk  linux_raid_member
└─md1      27.9T raid0 xfs               /scratch
nvme6n1     3.5T disk  linux_raid_member
└─md1      27.9T raid0 xfs               /scratch
nvme7n1     3.5T disk  linux_raid_member
└─md1      27.9T raid0 xfs               /scratch
ubuntu@gpu01:~$ cat /proc/mdstat
Personalities : [raid1] [raid0]
md1 : active raid0 nvme7n1[7] nvme6n1[6] nvme5n1[5] nvme4n1[4] nvme3n1[3] nvme2n1[2] nvme1n1[1] nvme0n1[0]
      30004854784 blocks super 1.2 512k chunks
 
md0 : active raid1 sdb2[1] sda2[0]
      937029632 blocks super 1.2 [2/2] [UU]
      bitmap: 0/7 pages [0KB], 65536KB chunk
 
unused devices: <none>
ubuntu@gpu01:~$ sudo mdadm --detail /dev/md0
/dev/md0:
           Version : 1.2
     Creation Time : Mon Nov  9 07:52:18 2026
        Raid Level : raid1
        Array Size : 937029632 (893.62 GiB 959.52 GB)
     Used Dev Size : 937029632 (893.62 GiB 959.52 GB)
      Raid Devices : 2
     Total Devices : 2
       Persistence : Superblock is persistent
 
     Intent Bitmap : Internal
 
       Update Time : Tue Nov 10 07:47:01 2026
             State : clean 
    Active Devices : 2
   Working Devices : 2
    Failed Devices : 0
     Spare Devices : 0
 
Consistency Policy : bitmap
 
              Name : gpu01:0  (local to host gpu01)
              UUID : 680ea68a:9f026461:1105b24c:c82f493b
            Events : 412
 
    Number   Major   Minor   RaidDevice State
       0       8        2        0      active sync   /dev/sda2
       1       8       18        1      active sync   /dev/sdb2
ubuntu@gpu01:~$ sudo mdadm --detail /dev/md1
/dev/md1:
           Version : 1.2
     Creation Time : Tue Nov 10 07:45:30 2026
        Raid Level : raid0
        Array Size : 30004854784 (27.94 TiB 30.72 TB)
      Raid Devices : 8
     Total Devices : 8
       Persistence : Superblock is persistent
 
       Update Time : Tue Nov 10 07:47:08 2026
             State : clean 
    Active Devices : 8
   Working Devices : 8
    Failed Devices : 0
     Spare Devices : 0
 
            Layout : original
        Chunk Size : 512K
 
Consistency Policy : none
 
              Name : gpu01:scratch  (local to host gpu01)
              UUID : 33130013:68488656:8c0a09bd:4c47bff8
            Events : 0
 
    Number   Major   Minor   RaidDevice State
       0     259        0        0      active sync   /dev/nvme0n1
       1     259        1        1      active sync   /dev/nvme1n1
       2     259        2        2      active sync   /dev/nvme2n1
       3     259        3        3      active sync   /dev/nvme3n1
       4     259        4        4      active sync   /dev/nvme4n1
       5     259        5        5      active sync   /dev/nvme5n1
       6     259        6        6      active sync   /dev/nvme6n1
       7     259        7        7      active sync   /dev/nvme7n1
ubuntu@gpu01:~$ df -hT /scratch
Filesystem     Type      Size  Used Avail Use% Mounted on
/dev/md1       xfs        28T  198G   28T   1% /scratch
ubuntu@gpu01:~$ cat /etc/fstab
# /etc/fstab: static file system information.
#
# <file system> <mount point>   <type>  <options>       <dump>  <pass>
/dev/disk/by-id/md-uuid-680ea68a:9f026461:1105b24c:c82f493b / ext4 defaults 0 1
/dev/disk/by-uuid/EA95-87E9 /boot/efi vfat defaults 0 1
UUID=0cdf77f1-a41b-409c-99a8-f34bfd46302e /scratch xfs noatime,nodev,nosuid,nofail,x-systemd.device-timeout=30 0 2
ubuntu@gpu01:~$ exit
logout
Connection to 10.20.0.11 closed.
ops@mgmt01:~/server-infrastructure$ ansible-playbook -i inventories/production.ini playbooks/data-disks.yml
 
PLAY [Data disks (scratch arrays on GPU nodes, ZFS pool on storage01)] *********
 
TASK [Gathering Facts] *********************************************************
ok: [gpu01]
 
TASK [Install mdadm, xfsprogs and smartmontools] *******************************
ok: [gpu01]
 
TASK [Install zfsutils-linux and smartmontools] ********************************
skipping: [gpu01]
 
TASK [Refuse to touch a disk that already holds a signature] *******************
ok: [gpu01]
 
TASK [Create the pool tank: RAIDZ2 over the 12 data drives (survives two failures)] ***
skipping: [gpu01]
 
TASK [Create datasets research, models and datasets] ***************************
skipping: [gpu01]
 
TASK [Send pool events by mail (zed) and keep the monthly scrub] ***************
skipping: [gpu01]
 
TASK [Create RAID0 scratch over the 8 local drives (speed, no protection)] *****
ok: [gpu01]
 
TASK [Make an XFS filesystem] **************************************************
ok: [gpu01]
 
TASK [Mount by filesystem UUID and record it in fstab] *************************
ok: [gpu01]
 
TASK [Save the array definition and rebuild the initramfs] *********************
ok: [gpu01]
 
TASK [Per-job scratch directory (Slurm prolog creates it, epilog deletes it)] ***
ok: [gpu01]
 
PLAY [Data disks (scratch arrays on GPU nodes, ZFS pool on storage01)] *********
 
TASK [Gathering Facts] *********************************************************
ok: [gpu02]
 
TASK [Install mdadm, xfsprogs and smartmontools] *******************************
changed: [gpu02]
 
TASK [Install zfsutils-linux and smartmontools] ********************************
skipping: [gpu02]
 
TASK [Refuse to touch a disk that already holds a signature] *******************
ok: [gpu02]
 
TASK [Create the pool tank: RAIDZ2 over the 12 data drives (survives two failures)] ***
skipping: [gpu02]
 
TASK [Create datasets research, models and datasets] ***************************
skipping: [gpu02]
 
TASK [Send pool events by mail (zed) and keep the monthly scrub] ***************
skipping: [gpu02]
 
TASK [Create RAID0 scratch over the 8 local drives (speed, no protection)] *****
changed: [gpu02]
 
TASK [Make an XFS filesystem] **************************************************
changed: [gpu02]
 
TASK [Mount by filesystem UUID and record it in fstab] *************************
changed: [gpu02]
 
TASK [Save the array definition and rebuild the initramfs] *********************
changed: [gpu02]
 
TASK [Per-job scratch directory (Slurm prolog creates it, epilog deletes it)] ***
changed: [gpu02]
 
PLAY [Data disks (scratch arrays on GPU nodes, ZFS pool on storage01)] *********
 
TASK [Gathering Facts] *********************************************************
ok: [gpu03]
 
TASK [Install mdadm, xfsprogs and smartmontools] *******************************
changed: [gpu03]
 
TASK [Install zfsutils-linux and smartmontools] ********************************
skipping: [gpu03]
 
TASK [Refuse to touch a disk that already holds a signature] *******************
ok: [gpu03]
 
TASK [Create the pool tank: RAIDZ2 over the 12 data drives (survives two failures)] ***
skipping: [gpu03]
 
TASK [Create datasets research, models and datasets] ***************************
skipping: [gpu03]
 
TASK [Send pool events by mail (zed) and keep the monthly scrub] ***************
skipping: [gpu03]
 
TASK [Create RAID0 scratch over the 8 local drives (speed, no protection)] *****
changed: [gpu03]
 
TASK [Make an XFS filesystem] **************************************************
changed: [gpu03]
 
TASK [Mount by filesystem UUID and record it in fstab] *************************
changed: [gpu03]
 
TASK [Save the array definition and rebuild the initramfs] *********************
changed: [gpu03]
 
TASK [Per-job scratch directory (Slurm prolog creates it, epilog deletes it)] ***
changed: [gpu03]
 
PLAY [Data disks (scratch arrays on GPU nodes, ZFS pool on storage01)] *********
 
TASK [Gathering Facts] *********************************************************
ok: [gpu04]
 
TASK [Install mdadm, xfsprogs and smartmontools] *******************************
changed: [gpu04]
 
TASK [Install zfsutils-linux and smartmontools] ********************************
skipping: [gpu04]
 
TASK [Refuse to touch a disk that already holds a signature] *******************
ok: [gpu04]
 
TASK [Create the pool tank: RAIDZ2 over the 12 data drives (survives two failures)] ***
skipping: [gpu04]
 
TASK [Create datasets research, models and datasets] ***************************
skipping: [gpu04]
 
TASK [Send pool events by mail (zed) and keep the monthly scrub] ***************
skipping: [gpu04]
 
TASK [Create RAID0 scratch over the 8 local drives (speed, no protection)] *****
changed: [gpu04]
 
TASK [Make an XFS filesystem] **************************************************
changed: [gpu04]
 
TASK [Mount by filesystem UUID and record it in fstab] *************************
changed: [gpu04]
 
TASK [Save the array definition and rebuild the initramfs] *********************
changed: [gpu04]
 
TASK [Per-job scratch directory (Slurm prolog creates it, epilog deletes it)] ***
changed: [gpu04]
 
PLAY [Data disks (scratch arrays on GPU nodes, ZFS pool on storage01)] *********
 
TASK [Gathering Facts] *********************************************************
ok: [storage01]
 
TASK [Install mdadm, xfsprogs and smartmontools] *******************************
skipping: [storage01]
 
TASK [Install zfsutils-linux and smartmontools] ********************************
changed: [storage01]
 
TASK [Refuse to touch a disk that already holds a signature] *******************
ok: [storage01]
 
TASK [Create the pool tank: RAIDZ2 over the 12 data drives (survives two failures)] ***
changed: [storage01]
 
TASK [Create datasets research, models and datasets] ***************************
changed: [storage01]
 
TASK [Send pool events by mail (zed) and keep the monthly scrub] ***************
changed: [storage01]
 
TASK [Create RAID0 scratch over the 8 local drives (speed, no protection)] *****
skipping: [storage01]
 
TASK [Make an XFS filesystem] **************************************************
skipping: [storage01]
 
TASK [Mount by filesystem UUID and record it in fstab] *************************
skipping: [storage01]
 
TASK [Save the array definition and rebuild the initramfs] *********************
skipping: [storage01]
 
TASK [Per-job scratch directory (Slurm prolog creates it, epilog deletes it)] ***
skipping: [storage01]
 
PLAY RECAP *********************************************************************
gpu01                      : ok=8    changed=0    unreachable=0    failed=0    skipped=4    rescued=0    ignored=0
gpu02                      : ok=8    changed=6    unreachable=0    failed=0    skipped=4    rescued=0    ignored=0
gpu03                      : ok=8    changed=6    unreachable=0    failed=0    skipped=4    rescued=0    ignored=0
gpu04                      : ok=8    changed=6    unreachable=0    failed=0    skipped=4    rescued=0    ignored=0
storage01                  : ok=6    changed=4    unreachable=0    failed=0    skipped=6    rescued=0    ignored=0
```
- Log in to storage01 and read the three layers: drives, pool, datasets.
- Read the properties that matter and where each value comes from.
- Create a sandbox dataset with a quota, and see the quota as the size df reports.
- Write a file, snapshot, delete the file, read it back from the snapshot, roll back.
- Start a scrub and read its progress. Leave the sandbox clean.
```bash
ops@mgmt01:~/server-infrastructure$ ssh ubuntu@10.20.0.31
Welcome to Ubuntu 24.04.3 LTS (GNU/Linux 6.8.0-87-generic x86_64)
 
 * Documentation:  https://help.ubuntu.com
 
  System information as of Tue, 10 Nov 2026 08:02:30 UTC
 
  System load:  0.08               Processes:             612
  Usage of /:   0.9% of 879.05GB   Users logged in:       0
  Memory usage: 1%                 IPv4 address for eno1.20: 10.20.0.31
 
Last login: never
ubuntu@storage01:~$ lsblk
NAME        SIZE TYPE  FSTYPE            MOUNTPOINTS
sda       894.3G disk
├─sda1      512M part  vfat              /boot/efi
└─sda2    893.8G part  linux_raid_member
  └─md0   893.6G raid1 ext4              /
sdb       894.3G disk
├─sdb1      512M part  vfat
└─sdb2    893.8G part  linux_raid_member
  └─md0   893.6G raid1 ext4              /
nvme0n1     3.5T disk
├─nvme0n1p1 3.5T part  zfs_member
└─nvme0n1p9   8M part
nvme1n1     3.5T disk
├─nvme1n1p1 3.5T part  zfs_member
└─nvme1n1p9   8M part
nvme2n1     3.5T disk
├─nvme2n1p1 3.5T part  zfs_member
└─nvme2n1p9   8M part
nvme3n1     3.5T disk
├─nvme3n1p1 3.5T part  zfs_member
└─nvme3n1p9   8M part
nvme4n1     3.5T disk
├─nvme4n1p1 3.5T part  zfs_member
└─nvme4n1p9   8M part
nvme5n1     3.5T disk
├─nvme5n1p1 3.5T part  zfs_member
└─nvme5n1p9   8M part
nvme6n1     3.5T disk
├─nvme6n1p1 3.5T part  zfs_member
└─nvme6n1p9   8M part
nvme7n1     3.5T disk
├─nvme7n1p1 3.5T part  zfs_member
└─nvme7n1p9   8M part
nvme8n1     3.5T disk
├─nvme8n1p1 3.5T part  zfs_member
└─nvme8n1p9   8M part
nvme9n1     3.5T disk
├─nvme9n1p1 3.5T part  zfs_member
└─nvme9n1p9   8M part
nvme10n1    3.5T disk
├─nvme10n1p1 3.5T part  zfs_member
└─nvme10n1p9   8M part
nvme11n1    3.5T disk
├─nvme11n1p1 3.5T part  zfs_member
└─nvme11n1p9   8M part
ubuntu@storage01:~$ zpool status tank
  pool: tank
 state: ONLINE
  scan: none requested
config:
 
	NAME                                                        STATE     READ WRITE CKSUM
	tank                                                        ONLINE       0     0     0
	  raidz2-0                                                  ONLINE       0     0     0
	    nvme-RS_Enterprise_NVMe_RI_U.2_3.84TB_PHAXJ7K001A3P8    ONLINE       0     0     0
	    nvme-RS_Enterprise_NVMe_RI_U.2_3.84TB_PHAXJ7K002A3P8    ONLINE       0     0     0
	    nvme-RS_Enterprise_NVMe_RI_U.2_3.84TB_PHAXJ7K003A3P8    ONLINE       0     0     0
	    nvme-RS_Enterprise_NVMe_RI_U.2_3.84TB_PHAXJ7K004A3P8    ONLINE       0     0     0
	    nvme-RS_Enterprise_NVMe_RI_U.2_3.84TB_PHAXJ7K005A3P8    ONLINE       0     0     0
	    nvme-RS_Enterprise_NVMe_RI_U.2_3.84TB_PHAXJ7K006A3P8    ONLINE       0     0     0
	    nvme-RS_Enterprise_NVMe_RI_U.2_3.84TB_PHAXJ7K007A3P8    ONLINE       0     0     0
	    nvme-RS_Enterprise_NVMe_RI_U.2_3.84TB_PHAXJ7K008A3P8    ONLINE       0     0     0
	    nvme-RS_Enterprise_NVMe_RI_U.2_3.84TB_PHAXJ7K009A3P8    ONLINE       0     0     0
	    nvme-RS_Enterprise_NVMe_RI_U.2_3.84TB_PHAXJ7K010A3P8    ONLINE       0     0     0
	    nvme-RS_Enterprise_NVMe_RI_U.2_3.84TB_PHAXJ7K011A3P8    ONLINE       0     0     0
	    nvme-RS_Enterprise_NVMe_RI_U.2_3.84TB_PHAXJ7K012A3P8    ONLINE       0     0     0
 
errors: No known data errors
ubuntu@storage01:~$ zpool list
NAME   SIZE  ALLOC   FREE  CKPOINT  EXPANDSZ   FRAG    CAP  DEDUP    HEALTH  ALTROOT
tank  41.9T  1.83T  40.1T        -         -     0%    4%  1.00x    ONLINE  -
ubuntu@storage01:~$ zfs list
NAME                      USED  AVAIL  REFER  MOUNTPOINT
tank                     1.52T  32.3T   219K  none
tank/datasets            88.0G  32.3T  88.0G  /datasets
tank/models               412G  32.3T   412G  /models
tank/research            1.04T  32.3T   256K  /research
tank/research/qm-search   420G  1.59T   420G  /research/qm-search
tank/research/qm-test     640G  1.38T   640G  /research/qm-test
ubuntu@storage01:~$ zfs get compression,compressratio,recordsize,atime,quota tank/research/qm-search
NAME                     PROPERTY       VALUE  SOURCE
tank/research/qm-search  compression    lz4    inherited from tank
tank/research/qm-search  compressratio  1.34x  -
tank/research/qm-search  recordsize     128K   default
tank/research/qm-search  atime          off    inherited from tank
tank/research/qm-search  quota          2.00T  local
ubuntu@storage01:~$ zfs get recordsize tank/models
NAME         PROPERTY    VALUE  SOURCE
tank/models  recordsize  1M     local
ubuntu@storage01:~$ zfs create -o quota=50G tank/research/sandbox
cannot create 'tank/research/sandbox': permission denied
# ✓ PASS (negative test): refused as required. creating a dataset changes the pool, and that needs root.
ubuntu@storage01:~$ sudo zfs create -o quota=50G tank/research/sandbox
ubuntu@storage01:~$ df -hT /research/sandbox
Filesystem             Type   Size  Used Avail Use% Mounted on
tank/research/sandbox  zfs     50G   96K   50G   1% /research/sandbox
ubuntu@storage01:~$ echo "qm-search: shard 03 re-embedded" | sudo tee /research/sandbox/notes.txt
qm-search: shard 03 re-embedded
ubuntu@storage01:~$ sudo zfs snapshot tank/research/sandbox@before-cleanup
ubuntu@storage01:~$ sudo rm /research/sandbox/notes.txt
ubuntu@storage01:~$ ls /research/sandbox
.zfs
ubuntu@storage01:~$ zfs list -t snapshot
NAME                                   USED  AVAIL  REFER  MOUNTPOINT
tank/research/sandbox@before-cleanup  56.0K      -  96.0K  -
ubuntu@storage01:~$ cat /research/sandbox/.zfs/snapshot/before-cleanup/notes.txt
qm-search: shard 03 re-embedded
ubuntu@storage01:~$ sudo zfs rollback tank/research/sandbox@before-cleanup
ubuntu@storage01:~$ cat /research/sandbox/notes.txt
qm-search: shard 03 re-embedded
ubuntu@storage01:~$ sudo zpool scrub tank
ubuntu@storage01:~$ zpool status tank
  pool: tank
 state: ONLINE
  scan: scrub in progress since Tue Nov 10 08:04:36 2026
	17.5G / 1.83T scanned at 4.12G/s, 14.6G / 1.83T issued at 2.96G/s
	0B repaired, 0.78% done, 00:14:53 to go
config:
 
	NAME                                                        STATE     READ WRITE CKSUM
	tank                                                        ONLINE       0     0     0
	  raidz2-0                                                  ONLINE       0     0     0
	    nvme-RS_Enterprise_NVMe_RI_U.2_3.84TB_PHAXJ7K001A3P8    ONLINE       0     0     0
	    nvme-RS_Enterprise_NVMe_RI_U.2_3.84TB_PHAXJ7K002A3P8    ONLINE       0     0     0
	    nvme-RS_Enterprise_NVMe_RI_U.2_3.84TB_PHAXJ7K003A3P8    ONLINE       0     0     0
	    nvme-RS_Enterprise_NVMe_RI_U.2_3.84TB_PHAXJ7K004A3P8    ONLINE       0     0     0
	    nvme-RS_Enterprise_NVMe_RI_U.2_3.84TB_PHAXJ7K005A3P8    ONLINE       0     0     0
	    nvme-RS_Enterprise_NVMe_RI_U.2_3.84TB_PHAXJ7K006A3P8    ONLINE       0     0     0
	    nvme-RS_Enterprise_NVMe_RI_U.2_3.84TB_PHAXJ7K007A3P8    ONLINE       0     0     0
	    nvme-RS_Enterprise_NVMe_RI_U.2_3.84TB_PHAXJ7K008A3P8    ONLINE       0     0     0
	    nvme-RS_Enterprise_NVMe_RI_U.2_3.84TB_PHAXJ7K009A3P8    ONLINE       0     0     0
	    nvme-RS_Enterprise_NVMe_RI_U.2_3.84TB_PHAXJ7K010A3P8    ONLINE       0     0     0
	    nvme-RS_Enterprise_NVMe_RI_U.2_3.84TB_PHAXJ7K011A3P8    ONLINE       0     0     0
	    nvme-RS_Enterprise_NVMe_RI_U.2_3.84TB_PHAXJ7K012A3P8    ONLINE       0     0     0
 
errors: No known data errors
ubuntu@storage01:~$ sudo zfs destroy tank/research/sandbox@before-cleanup
ubuntu@storage01:~$ sudo zfs destroy tank/research/sandbox
ubuntu@storage01:~$ exit
logout
Connection to 10.20.0.31 closed.
ops@mgmt01:~/server-infrastructure$ 
```

### 74. Shared storage for datasets and models
- storage01 via nfs
  - /research: read+write
  - /models: read-only
  - /datasets: not mounted in computing nodes
    - Approval from data custodian is required
- Kerberos privacy
  - The real user -> ticket -> encrypted -> storage01 
- What krb5p needs
  - Kerberos realm
  - service principals
  - Same user IDs

### 75. Lab: export from storage01, mount with Kerberos privacy
- Step 4.9
  - Read the exports and the play.
  - Run it on all servers.
  - Check the mount options on the compute nodes.
```bash
ops@mgmt01:~/server-infrastructure$ cd ~/server-infrastructure
ops@mgmt01:~/server-infrastructure$ cat files/nfs/exports
/research  10.50.0.0/24(rw,sync,sec=krb5p,root_squash,crossmnt,no_subtree_check)
/models    10.50.0.0/24(ro,sync,sec=krb5p,root_squash,crossmnt,no_subtree_check)
/datasets  10.50.0.0/24(ro,sync,sec=krb5p,root_squash,crossmnt,no_subtree_check)
ops@mgmt01:~/server-infrastructure$ ansible-playbook -i inventories/production.ini playbooks/storage.yml
 
PLAY [Shared storage with Kerberos privacy] ************************************
 
TASK [Gathering Facts] *********************************************************
ok: [gpu01]
ok: [gpu02]
ok: [gpu03]
ok: [gpu04]
ok: [storage01]
 
TASK [Install the NFS server] **************************************************
skipping: [gpu01]
skipping: [gpu02]
skipping: [gpu03]
skipping: [gpu04]
changed: [storage01]
 
TASK [Export /research, /models and /datasets] *********************************
skipping: [gpu01]
skipping: [gpu02]
skipping: [gpu03]
skipping: [gpu04]
changed: [storage01]
 
TASK [Reload the export table] *************************************************
skipping: [gpu01]
skipping: [gpu02]
skipping: [gpu03]
skipping: [gpu04]
changed: [storage01]
 
TASK [Install NFS client and Kerberos] *****************************************
changed: [gpu01]
changed: [gpu02]
changed: [gpu03]
changed: [gpu04]
skipping: [storage01]
 
TASK [Mount /mnt/research with sec=krb5p] **************************************
changed: [gpu01]
changed: [gpu02]
changed: [gpu03]
changed: [gpu04]
skipping: [storage01]
 
TASK [Mount /mnt/models read-only] *********************************************
changed: [gpu01]
changed: [gpu02]
changed: [gpu03]
changed: [gpu04]
skipping: [storage01]
 
PLAY RECAP *********************************************************************
gpu01                      : ok=4    changed=3    unreachable=0    failed=0    skipped=3    rescued=0    ignored=0
gpu02                      : ok=4    changed=3    unreachable=0    failed=0    skipped=3    rescued=0    ignored=0
gpu03                      : ok=4    changed=3    unreachable=0    failed=0    skipped=3    rescued=0    ignored=0
gpu04                      : ok=4    changed=3    unreachable=0    failed=0    skipped=3    rescued=0    ignored=0
storage01                  : ok=4    changed=3    unreachable=0    failed=0    skipped=3    rescued=0    ignored=0
 
ops@mgmt01:~/server-infrastructure$ ansible -i inventories/production.ini compute -m ansible.builtin.command -a "findmnt /mnt/research"
gpu01 | CHANGED | rc=0 >>
TARGET        SOURCE                           FSTYPE OPTIONS
/mnt/research storage01.lab.internal:/research nfs4   rw,nosuid,nodev,relatime,vers=4.2,rsize=1048576,wsize=1048576,hard,proto=tcp,sec=krb5p,clientaddr=10.50.0.11
gpu02 | CHANGED | rc=0 >>
TARGET        SOURCE                           FSTYPE OPTIONS
/mnt/research storage01.lab.internal:/research nfs4   rw,nosuid,nodev,relatime,vers=4.2,rsize=1048576,wsize=1048576,hard,proto=tcp,sec=krb5p,clientaddr=10.50.0.12
gpu03 | CHANGED | rc=0 >>
TARGET        SOURCE                           FSTYPE OPTIONS
/mnt/research storage01.lab.internal:/research nfs4   rw,nosuid,nodev,relatime,vers=4.2,rsize=1048576,wsize=1048576,hard,proto=tcp,sec=krb5p,clientaddr=10.50.0.13
gpu04 | CHANGED | rc=0 >>
TARGET        SOURCE                           FSTYPE OPTIONS
/mnt/research storage01.lab.internal:/research nfs4   rw,nosuid,nodev,relatime,vers=4.2,rsize=1048576,wsize=1048576,hard,proto=tcp,sec=krb5p,clientaddr=10.50.0.14
ops@mgmt01:~/server-infrastructure$ ansible -i inventories/production.ini gpu01 -m ansible.builtin.command -a "findmnt /mnt/models"
gpu01 | CHANGED | rc=0 >>
TARGET      SOURCE                         FSTYPE OPTIONS
/mnt/models storage01.lab.internal:/models nfs4   ro,nosuid,nodev,relatime,vers=4.2,rsize=1048576,wsize=1048576,hard,proto=tcp,sec=krb5p,clientaddr=10.50.0.11
ops@mgmt01:~/server-infrastructure$ ansible -i inventories/production.ini gpu01 -m ansible.builtin.command -a "df -hT /mnt/research"
gpu01 | CHANGED | rc=0 >>
Filesystem                         Type  Size  Used Avail Use% Mounted on
storage01.lab.internal:/research nfs4   33T  256K   33T   1% /mnt/research
```
- Where should a job write?
  - /mnt/research: results to keep. On the pool, snapshots
  - /scratch: fast temporary files, job's folder deleted at its end

### 76. Prove the whole stack, layer by layer

### 77. Lab: read every layer back, then sign Gate 4
- Step 4.10 & Gate 4
  - On gpu01, read OS, kernel, packages and holds.
  - Read the loaded driver and who signed it.
  - Try nvcc and docker: both are absent by design. Read why in the note.
  - Check the services, then run the stack report for every server.
  - As a researcher, start a CUDA container on one GPU through Slurm.
```bash
ops@mgmt01:~/server-infrastructure$ ssh ubuntu@10.20.0.11
Welcome to Ubuntu 24.04.3 LTS (GNU/Linux 6.8.0-87-generic x86_64)
 
 * Documentation:  https://help.ubuntu.com
 
  System information as of Tue, 10 Nov 2026 08:10:54 UTC
 
  System load:  0.08               Processes:             612
  Usage of /:   0.9% of 879.05GB   Users logged in:       0
  Memory usage: 1%                 IPv4 address for eno1.20: 10.20.0.11
 
Last login: never
ubuntu@gpu01:~$ lsb_release -a
No LSB modules are available.
Distributor ID:	Ubuntu
Description:	Ubuntu 24.04.3 LTS
Release:	24.04
Codename:	noble
ubuntu@gpu01:~$ uname -r
6.8.0-87-generic
ubuntu@gpu01:~$ dpkg -l | grep -E "nvidia|containerd|slurm|apptainer|mdadm"
ii  apptainer                                     1.4.2-1                        amd64        Application containers for Linux: runs SIF images as the calling user, no daemon
ii  containerd                                    1.7.24-0ubuntu1~24.04.2        amd64        daemon to control runC
ii  libnvidia-compute-570                         570.195.03-0ubuntu0.24.04.1    amd64        NVIDIA libcompute package
ii  libnvidia-container1                          1.17.4-1                       amd64        NVIDIA container runtime library
hi  linux-modules-nvidia-570-open-6.8.0-87-generic 6.8.0-87.88+1                  amd64        Linux kernel nvidia modules for version 6.8.0-87
ii  mdadm                                         4.3-1ubuntu2.1                 amd64        Tool to administer Linux MD arrays (software RAID)
ii  nvidia-container-toolkit                      1.17.4-1                       amd64        NVIDIA Container toolkit
ii  nvidia-container-toolkit-base                 1.17.4-1                       amd64        NVIDIA Container Toolkit Base
hi  nvidia-driver-570-open                        570.195.03-0ubuntu0.24.04.1    amd64        NVIDIA driver (open kernel) metapackage
ii  nvidia-utils-570                              570.195.03-0ubuntu0.24.04.1    amd64        NVIDIA driver support binaries
ii  slurm-wlm-basic-plugins                       23.11.4-1.2ubuntu5             amd64        Slurm Workload Manager basic plugins
ii  slurmd                                        23.11.4-1.2ubuntu5             amd64        SLURM compute node daemon
ubuntu@gpu01:~$ apt-mark showhold
linux-image-6.8.0-87-generic
linux-modules-nvidia-570-open-6.8.0-87-generic
nvidia-driver-570-open
ubuntu@gpu01:~$ cat /proc/driver/nvidia/version
NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  570.195.03  Release Build  (dvs-builder@U22-I3-AF03-09-1)  Fri Sep 19 21:48:31 UTC 2025
GCC version:  gcc version 13.3.0 (Ubuntu 13.3.0-6ubuntu2~24.04)
ubuntu@gpu01:~$ modinfo nvidia | grep -E "^version|^signer"
version:        570.195.03
signer:         Canonical Ltd. Kernel Module Signing
ubuntu@gpu01:~$ nvidia-smi -L
GPU 0: NVIDIA L40S (UUID: GPU-75b95685-824e-5620-79da-12ff2afa8452)
GPU 1: NVIDIA L40S (UUID: GPU-aab4fcfc-b908-342b-fed5-bb8ea6e20d95)
GPU 2: NVIDIA L40S (UUID: GPU-0bc20997-14da-9a0a-6fe2-c1e1332b71cc)
GPU 3: NVIDIA L40S (UUID: GPU-40bdb00e-4b94-7815-f4de-6a70af12fb0f)
ubuntu@gpu01:~$ nvcc --version
Command 'nvcc' not found, but can be installed with:
sudo apt install nvidia-cuda-toolkit
ubuntu@gpu01:~$ docker --version
Command 'docker' not found, but can be installed with:
sudo snap install docker         # version 28.1.1+1, or
sudo apt  install docker.io      # version 26.1.3-0ubuntu1~24.04.1
sudo apt  install podman-docker  # version 4.9.3+ds1-1ubuntu0.2
See 'snap info docker' for additional versions.
ubuntu@gpu01:~$ nvidia-ctk --version
NVIDIA Container Toolkit CLI version 1.17.4
commit: 9b69590c7428470a72f2ae05f826412976af1395
ubuntu@gpu01:~$ containerd --version
containerd github.com/containerd/containerd 1.7.24 
ubuntu@gpu01:~$ systemctl is-active containerd slurmd munge nvidia-persistenced chrony auditd ufw
active
active
active
active
active
active
active
ubuntu@gpu01:~$ systemctl status slurmd
● slurmd.service - Slurm node daemon
     Loaded: loaded (/usr/lib/systemd/system/slurmd.service; enabled; preset: enabled)
     Active: active (running) since Tue 2026-11-10 04:56:05 UTC; 3h 16min ago
   Main PID: 2419 (slurmd)
      Tasks: 2 (limit: 618553)
     Memory: 6.1M (peak: 9.8M)
        CPU: 1.204s
     CGroup: /system.slice/slurmd.service
             └─2419 /usr/sbin/slurmd --systemd
ubuntu@gpu01:~$ exit
logout
Connection to 10.20.0.11 closed.
ops@mgmt01:~/server-infrastructure$ cd ~/server-infrastructure
ops@mgmt01:~/server-infrastructure$ cat bin/stack-report.sh
#!/usr/bin/env bash
# Ask every server, layer by layer, what is really installed and running,
# and compare it with group_vars/versions.yml. Read-only.
set -euo pipefail
ansible -i inventories/production.ini all -b -m ansible.builtin.script -a bin/collect-stack.sh --one-line \
  | python3 bin/render-stack.py --expected group_vars/versions.yml
ops@mgmt01:~/server-infrastructure$ ./bin/stack-report.sh
layer               expected                              gpu01     gpu02     gpu03     gpu04     storage01
------------------- ------------------------------------- --------- --------- --------- --------- ---------
OS image            Ubuntu 24.04.3, kernel 6.8.0-87       ok        ok        ok        ok        ok
OS disk             md0 raid1 [UU], / on ext4             ok        ok        ok        ok        ok
Data disks          md1 raid0 /scratch, zpool tank raidz2 ok        ok        ok        ok        ok
Secure baseline     sshd policy, ufw, auditd, chrony      ok        ok        ok        ok        ok
Logs and metrics    rsyslog forward, node exporter        ok        ok        ok        ok        ok
GPU driver          driver 570.195.03 (open), 4 GPUs      ok        ok        ok        ok        n/a
Container runtime   containerd 1.7.24, nvidia-ctk 1.17.4  ok        ok        ok        ok        n/a
Scheduler           slurmd 23.11.4, munge, apptainer      ok        ok        ok        ok        n/a
Shared storage      NFSv4.2 sec=krb5p                     ok        ok        ok        ok        ok
CUDA in containers  image cuda12.6 on driver 12.8         ok        ok        ok        ok        n/a
 
stack complete on 5 of 5 servers
# On research workstation
mei@ws-research01:~$ srun --gres=gpu:1 apptainer exec --nv /mnt/models/containers/nvidia/cuda_12.6.2-base-ubuntu24.04.sif nvidia-smi -L
GPU 0: NVIDIA L40S (UUID: GPU-75b95685-824e-5620-79da-12ff2afa8452)
mei@ws-research01:~$ srun --gres=gpu:1 apptainer exec --nv docker://nvidia/cuda:12.6.2-base-ubuntu24.04 nvidia-smi -L
FATAL:   Unable to handle docker://nvidia/cuda:12.6.2-base-ubuntu24.04 uri: failed to get checksum for docker://nvidia/cuda:12.6.2-base-ubuntu24.04: pinging container registry registry-1.docker.io: Get "https://registry-1.docker.io/v2/": dial tcp: lookup registry-1.docker.io on 10.20.0.53:53: no such host
srun: error: gpu01: task 0: Exited with exit code 255
```
- Read the eight items on the Gate 4 screen.
- Fix what fails in the step that owns it.
- Sign off when all pass.
- Gate 4: workload acceptance
  - GPU, container, scheduler and storage checklist · 8/8
    1. Approved GPU driver on every GPU node, all GPUs present
    2. No driver or kernel errors in the boot log
    3. Containers can use a GPU, only from the internal registry
    4. Scheduler sees every node and every GPU
    5. A job gets only the GPUs it was allocated
    6. Shared storage mounted with Kerberos privacy
    7. Data disks built by the play and mounted on every server
    8. Every layer of the stack read back from the servers

### 78. Section 7 recap: from servers to a cluster
- Each gpu node
  - baseline
  - signed driver
  - container runtime
  - Slurm daemon
  - Fast scratch
  - Shared storage

### Quiz 7: Section 7 quiz: GPU driver, containers, Slurm and storage
- Nvcc is missing in the computing nodes on purpose - each project's image brings its own CUDA and framework so the hosts stay identical on every node
- Instead of /dev/sda or /dev/nvme01, we use /dev/disk/by-id path, as kernel name may change drives while serial number cannot move

## Section 8: Prove it: burn-in, acceptance and security

### 79. Burn-in: CPU, memory, disks, GPUs

### 80. Lab: burn in the canary, part by part
- Steps 5.1-5.4
  - Install the verification tools with a play.
  - Read the BMC health of gpu01, then of all servers.
```bash
ops@mgmt01:~/server-infrastructure$ cd ~/server-infrastructure
ops@mgmt01:~/server-infrastructure$ ansible-playbook -i inventories/production.ini playbooks/verify-tools.yml
 
PLAY [Install verification tools] **********************************************
 
TASK [Gathering Facts] *********************************************************
ok: [gpu01]
ok: [gpu02]
ok: [gpu03]
ok: [gpu04]
ok: [storage01]
 
TASK [Install burn-in and diagnostic packages] *********************************
changed: [gpu01]
changed: [gpu02]
changed: [gpu03]
changed: [gpu04]
changed: [storage01]
 
TASK [Install NVIDIA DCGM on GPU nodes] ****************************************
changed: [gpu01]
changed: [gpu02]
changed: [gpu03]
changed: [gpu04]
skipping: [storage01]
 
PLAY RECAP *********************************************************************
gpu01                      : ok=3    changed=2    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
gpu02                      : ok=3    changed=2    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
gpu03                      : ok=3    changed=2    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
gpu04                      : ok=3    changed=2    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
storage01                  : ok=2    changed=1    unreachable=0    failed=0    skipped=1    rescued=0    ignored=0
 
ops@mgmt01:~/server-infrastructure$ cat bin/bmc-health.sh
#!/usr/bin/env bash
# Read sensors and the System Event Log of one BMC (or all) through Redfish.
# Session token from the vault; TLS verified against the internal CA.
set -euo pipefail
rf() { curl --fail --silent --show-error --cacert /etc/pki/bmc-ca.pem -H "X-Auth-Token: $(vault read -field=session "bmc/$1/svc-monitor")" "https://$2/redfish/v1/$3"; }
for node in $NODES; do
  ip=$(awk -F, -v n="$node" '$1==n{print $5}' ~/cluster-design/assets.csv)
  rf "$node" "$ip" Chassis/System.Embedded.1/Thermal | jq -r '.Temperatures[] | [.Name, .ReadingCelsius, .Status.Health] | @tsv'
  rf "$node" "$ip" Chassis/System.Embedded.1/Power   | jq -r '.PowerSupplies[] | [.Name, .Status.Health] | @tsv'
  rf "$node" "$ip" Managers/BMC.Embedded.1/LogServices/Sel/Entries | jq -r '.Members[] | select(.Severity != "OK") | [.Created, .Severity, .Message] | @tsv'
done
ops@mgmt01:~/server-infrastructure$ ./bin/bmc-health.sh gpu01
== gpu01 (10.10.0.11)
Inlet Temp	22	OK
CPU1 Temp	41	OK
CPU2 Temp	42	OK
PS1 Status	OK
PS2 Status	OK
SEL: no entries above OK
ops@mgmt01:~/server-infrastructure$ ./bin/bmc-health.sh all
== gpu01 (10.10.0.11)
Inlet Temp	22	OK
CPU1 Temp	41	OK
CPU2 Temp	42	OK
PS1 Status	OK
PS2 Status	OK
SEL: no entries above OK
== gpu02 (10.10.0.12)
Inlet Temp	23	OK
CPU1 Temp	42	OK
CPU2 Temp	43	OK
PS1 Status	OK
PS2 Status	OK
SEL: no entries above OK
== gpu03 (10.10.0.13)
Inlet Temp	22	OK
CPU1 Temp	43	OK
CPU2 Temp	44	OK
PS1 Status	OK
PS2 Status	OK
SEL: no entries above OK
== gpu04 (10.10.0.14)
Inlet Temp	23	OK
CPU1 Temp	44	OK
CPU2 Temp	45	OK
PS1 Status	OK
PS2 Status	OK
SEL: no entries above OK
== storage01 (10.10.0.31)
Inlet Temp	22	OK
CPU1 Temp	45	OK
CPU2 Temp	46	OK
PS1 Status	OK
PS2 Status	OK
SEL: no entries above OK
== mgmt01 (10.10.0.41)
Inlet Temp	23	OK
CPU1 Temp	46	OK
CPU2 Temp	47	OK
PS1 Status	OK
PS2 Status	OK
SEL: no entries above OK
```

### 81. The whole fleet and the acceptance report

### 82. Lab: the network, the whole fleet, the report, Gate 5
- Step 5.5-5.7 & Gate 5
  - Check the negotiated speed of the data NIC.
  - Measure throughput to gpu02.
  - As the researcher, run the all-reduce test on four GPUs.
```bash
mei@ws-research01:~$ sinfo
PARTITION AVAIL  TIMELIMIT  NODES  STATE NODELIST
gpu*         up 2-00:00:00      4   idle gpu[01-04]
mei@ws-research01:~$ srun --gres=gpu:1 -c 2 --mem=4G --time=00:05:00 nvidia-smi -L
GPU 0: NVIDIA L40S (UUID: GPU-75b95685-824e-5620-79da-12ff2afa8452)
mei@ws-research01:~$ srun --gres=gpu:1 -c 2 hostname
gpu01
mei@ws-research01:~$ srun --gres=gpu:5 nvidia-smi -L
srun: error: Unable to allocate resources: Requested node configuration is not available
mei@ws-research01:~$ ssh mei@10.20.0.11
ssh: connect to host 10.20.0.11 port 22: Connection timed out
mei@ws-research01:~$ srun --gres=gpu:1 apptainer exec --nv /mnt/models/containers/nvidia/cuda_12.6.2-base-ubuntu24.04.sif nvidia-smi -L
GPU 0: NVIDIA L40S (UUID: GPU-75b95685-824e-5620-79da-12ff2afa8452)
mei@ws-research01:~$ srun --gres=gpu:1 apptainer exec --nv docker://nvidia/cuda:12.6.2-base-ubuntu24.04 nvidia-smi -L
FATAL:   Unable to handle docker://nvidia/cuda:12.6.2-base-ubuntu24.04 uri: failed to get checksum for docker://nvidia/cuda:12.6.2-base-ubuntu24.04: pinging container registry registry-1.docker.io: Get "https://registry-1.docker.io/v2/": dial tcp: lookup registry-1.docker.io on 10.20.0.53:53: no such host
srun: error: gpu01: task 0: Exited with exit code 255
mei@ws-research01:~$ srun --gres=gpu:4 -c 8 all_reduce_perf -b 8M -e 128M -f 2 -g 4
# nThread 1 nGpus 4 minBytes 8388608 maxBytes 134217728 step: 2(factor) warmup iters: 5 iters: 20 agg iters: 1 validation: 1 graph: 0
#
# Using devices
#  Rank  0 Group  0 Pid  61204 on      gpu01 device  0 [0x17] NVIDIA L40S
#  Rank  1 Group  0 Pid  61204 on      gpu01 device  1 [0x65] NVIDIA L40S
#  Rank  2 Group  0 Pid  61204 on      gpu01 device  2 [0xb1] NVIDIA L40S
#  Rank  3 Group  0 Pid  61204 on      gpu01 device  3 [0xca] NVIDIA L40S
#
#                                                              out-of-place                       in-place
#       size         count      type   redop    root     time   algbw   busbw #wrong     time   algbw   busbw #wrong
#        (B)    (elements)                               (us)  (GB/s)  (GB/s)            (us)  (GB/s)  (GB/s)
     8388608       2097152     float     sum      -1    612.4   13.70   20.55      0    604.9   13.87   20.80      0
    16777216       4194304     float     sum      -1   1190.3   14.09   21.14      0   1183.7   14.17   21.26      0
    33554432       8388608     float     sum      -1   2351.8   14.27   21.40      0   2344.0   14.32   21.47      0
    67108864      16777216     float     sum      -1   4688.1   14.31   21.47      0   4679.6   14.34   21.51      0
   134217728      33554432     float     sum      -1   9361.7   14.34   21.51      0   9350.2   14.35   21.53      0
# Out of bounds values : 0 OK
# Avg bus bandwidth    : 21.2647
#
(illustrative figures for a 4 x L40S node without NVLink; not a measurement)
mei@ws-research01:~$ 
```  
- Read the play and run it.
- Compare versions with the pins.
- Dry-run the baseline: it must report no change.

<img src="./part82.png" height="400">

- Fault active: A DIMM corrects errors under load (gpu02)
  - Symptom. The suite fails on gpu02 at "Memory error counters must be zero". The server otherwise works.
  - Diagnose
    mgmt01: cd ~/server-infrastructure
    mgmt01: ansible-playbook -i inventories/production.ini playbooks/verify.yml --limit gpu02
    mgmt01: ansible -i inventories/production.ini gpu02 -b -m ansible.builtin.command -a "ras-mc-ctl --summary"
    mgmt01: ./bin/bmc-health.sh gpu02
  - How to read it. rasdaemon counted 412 corrected errors on CPU2_DIMM_B4, and the BMC event log names the same DIMM. Two independent sources agree, so this is the module, not the software.
  - Fix. Drain gpu02, have the technician replace DIMM B4 on the Rack screen, run the suite on that node again, then return it to service.
    - mgmt01: sudo scontrol update nodename=gpu02 state=drain reason="DIMM B4"
    - mgmt01: sinfo
  - At Rack, Technician replaces the part (opens the Rack screen)
    - mgmt01: ansible-playbook -i inventories/production.ini playbooks/verify.yml --limit gpu02
    - mgmt01: sudo scontrol update nodename=gpu02 state=resume
    - mgmt01: ./bin/bmc-health.sh all
- Fault active: A GPU falls off the bus under stress (gpu03)
  - Symptom. The suite fails on gpu03 at "GPU diagnostics": Xid 79 on GPU 2. nvidia-smi then lists three GPUs.
  - Diagnose
    - mgmt01: cd ~/server-infrastructure
    - mgmt01: ansible-playbook -i inventories/production.ini playbooks/verify.yml --limit gpu03
    - mgmt01: ansible -i inventories/production.ini gpu03 -b -m ansible.builtin.command -a "nvidia-smi -L"
    - mgmt01: ansible -i inventories/production.ini gpu03 -b -m ansible.builtin.shell -a "dmesg | grep -i xid"
    - mgmt01: ./bin/bmc-health.sh gpu03
  - How to read it. Xid 79 means the GPU stopped answering on PCIe. Together with a bus fatal error at slot 5 in the BMC log it points at the card, its riser or its power cable. A reboot may bring it back until the next heavy job.
  - Fix. Drain gpu03, have the technician replace the GPU in slot 5 on the Rack screen, run the suite on that node again, then return it to service.
    - mgmt01: sudo scontrol update nodename=gpu03 state=drain reason="the GPU in slot 5"
    - mgmt01: sinfo
    - At Rack,  Technician replaces the part (opens the Rack screen)
      - mgmt01: ansible-playbook -i inventories/production.ini playbooks/verify.yml --limit gpu03
      - mgmt01: sudo scontrol update nodename=gpu03 state=resume
      - mgmt01: ./bin/bmc-health.sh all
- Fault active: An NVMe drive is worn out (gpu04)
  - Symptom. The suite fails on gpu04 at "Disk health": nvme3n1 reports a critical warning.
  - Diagnose
    - mgmt01: cd ~/server-infrastructure
    - mgmt01: ansible-playbook -i inventories/production.ini playbooks/verify.yml --limit gpu04
    - mgmt01: ansible -i inventories/production.ini gpu04 -b -m ansible.builtin.command -a "nvme smart-log /dev/nvme3n1"
    - mgmt01: ansible -i inventories/production.ini gpu04 -b -m ansible.builtin.command -a "smartctl -H /dev/nvme3n1"
    - mgmt01: ./bin/bmc-health.sh gpu04
  - How to read it. critical_warning 0x4, 97% of rated life used, 38 media errors, 31,402 power-on hours. This drive is not new: it does not match the purchase record. Besides replacing it, raise it with the supplier.
  - Fix. Drain gpu04, have the technician replace NVMe drive 3 on the Rack screen, run the suite on that node again, then return it to service.
    - mgmt01: sudo scontrol update nodename=gpu04 state=drain reason="NVMe drive 3"
    - mgmt01: sinfo
  - At Rack, Technician replaces the part (opens the Rack screen)
    - mgmt01: ansible-playbook -i inventories/production.ini playbooks/verify.yml --limit gpu04
    - mgmt01: sudo scontrol update nodename=gpu04 state=resume
    - mgmt01: ./bin/bmc-health.sh all
```bash
ops@mgmt01:~/server-infrastructure$ cd ~/server-infrastructure
ops@mgmt01:~/server-infrastructure$ cat playbooks/verify.yml
---
- name: Hardware and software acceptance
  hosts: all
  become: true
  # no serial: every server is tested, and one failure does not hide the others
 
  tasks:
    - name: CPU and memory burn-in (stress-ng, 10 min)
      ansible.builtin.command: stress-ng --cpu 0 --vm 8 --vm-bytes 80% --timeout 10m --metrics-brief
      changed_when: false
 
    - name: Memory error counters must be zero
      ansible.builtin.command: ras-mc-ctl --summary
      register: ras
      changed_when: false
      failed_when: "'No Memory errors' not in ras.stdout"
 
    - name: Disk health (SMART and NVMe log)
      ansible.builtin.script: files/verify/disk-health.sh
      changed_when: false
 
    - name: Disk read benchmark (fio, read-only)
      ansible.builtin.script: files/verify/fio-read.sh
      changed_when: false
 
    - name: GPU diagnostics (dcgmi diag -r 3)
      ansible.builtin.command: dcgmi diag -r 3
      changed_when: false
      when: "'compute' in group_names"
 
    - name: Link speed and throughput
      ansible.builtin.script: files/verify/net-check.sh
      changed_when: false
 
    - name: Record the result
      ansible.builtin.copy:
        dest: /var/lib/acceptance/passed
        content: "{{ ansible_date_time.iso8601 }} commit {{ lookup('pipe', 'git rev-parse --short HEAD') }}\n"
ops@mgmt01:~/server-infrastructure$ ansible-playbook -i inventories/production.ini playbooks/verify.yml
 
PLAY [Hardware and software acceptance] ****************************************
 
TASK [Gathering Facts] *********************************************************
ok: [gpu01]
ok: [gpu02]
ok: [gpu03]
ok: [gpu04]
ok: [storage01]
 
TASK [CPU and memory burn-in (stress-ng, 10 min)] ******************************
ok: [gpu01]
ok: [gpu02]
ok: [gpu03]
ok: [gpu04]
ok: [storage01]
 
TASK [Memory error counters must be zero] **************************************
ok: [gpu01]
fatal: [gpu02]: FAILED! => {"changed": false, "failed_when_result": true, "stdout": "Memory controller events summary:\n\tCorrected on DIMM Label(s): 'CPU2_DIMM_B4' location: 1:1:0 errors: 412"}
ok: [gpu03]
ok: [gpu04]
ok: [storage01]
 
TASK [Disk health (SMART and NVMe log)] ****************************************
ok: [gpu01]
ok: [gpu03]
fatal: [gpu04]: FAILED! => {"changed": false, "rc": 1, "stdout": "nvme3n1: critical_warning 0x04 (reliability degraded), percentage_used 97%, media_errors 38"}
ok: [storage01]
 
TASK [Disk read benchmark (fio, read-only)] ************************************
ok: [gpu01]
ok: [gpu03]
ok: [storage01]
 
TASK [GPU diagnostics (dcgmi diag -r 3)] ***************************************
ok: [gpu01]
fatal: [gpu03]: FAILED! => {"changed": false, "rc": 226, "stdout": "Targeted Stress: Fail - GPU 2: Xid 79 detected: GPU has fallen off the bus"}
skipping: [storage01]
 
TASK [Link speed and throughput] ***********************************************
ok: [gpu01]
ok: [storage01]
 
TASK [Record the result] *******************************************************
changed: [gpu01]
changed: [storage01]
 
PLAY RECAP *********************************************************************
gpu01                      : ok=8    changed=1    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
gpu02                      : ok=2    changed=0    unreachable=0    failed=1    skipped=0    rescued=0    ignored=0
gpu03                      : ok=5    changed=0    unreachable=0    failed=1    skipped=0    rescued=0    ignored=0
gpu04                      : ok=3    changed=0    unreachable=0    failed=1    skipped=0    rescued=0    ignored=0
storage01                  : ok=7    changed=1    unreachable=0    failed=0    skipped=1    rescued=0    ignored=0
 
ops@mgmt01:~/server-infrastructure$ ./bin/verify-versions.sh
server      kernel               nvidia-open   containerd  nvidia-ctk  slurmd    result
----------  -------------------  ------------  ----------  ----------  --------  ------
gpu01       6.8.0-87-generic     570.195.03    1.7.24      1.17.4      23.11.4   PINNED
gpu02       6.8.0-87-generic     570.195.03    1.7.24      1.17.4      23.11.4   PINNED
gpu03       6.8.0-87-generic     570.195.03    1.7.24      1.17.4      23.11.4   PINNED
gpu04       6.8.0-87-generic     570.195.03    1.7.24      1.17.4      23.11.4   PINNED
storage01   6.8.0-87-generic     -             -           -           -         PINNED
 
all servers match group_vars/versions.yml
ops@mgmt01:~/server-infrastructure$ ansible-playbook -i inventories/production.ini playbooks/baseline.yml --check
 
PLAY [Ubuntu secure baseline] **************************************************
 
TASK [Gathering Facts] *********************************************************
ok: [gpu01]
 
TASK [Verify approved Ubuntu version] ******************************************
ok: [gpu01] => {
    "changed": false,
    "msg": "All assertions passed"
}
 
TASK [Install baseline packages] ***********************************************
ok: [gpu01]
 
TASK [Configure SSH security policy] *******************************************
ok: [gpu01]
 
TASK [Remove unmanaged sshd drop-in files] *************************************
ok: [gpu01]
 
TASK [Permit Ansible controller SSH] *******************************************
ok: [gpu01]
 
TASK [Permit bastion SSH] ******************************************************
ok: [gpu01]
 
TASK [Deny incoming traffic by default] ****************************************
ok: [gpu01]
 
TASK [Enable host firewall] ****************************************************
ok: [gpu01]
 
TASK [Enable time synchronization] *********************************************
ok: [gpu01]
 
TASK [Enable audit daemon] *****************************************************
ok: [gpu01]
 
PLAY [Ubuntu secure baseline] **************************************************
 
TASK [Gathering Facts] *********************************************************
ok: [gpu02]
 
TASK [Verify approved Ubuntu version] ******************************************
ok: [gpu02] => {
    "changed": false,
    "msg": "All assertions passed"
}
 
TASK [Install baseline packages] ***********************************************
ok: [gpu02]
 
TASK [Configure SSH security policy] *******************************************
ok: [gpu02]
 
TASK [Remove unmanaged sshd drop-in files] *************************************
ok: [gpu02]
 
TASK [Permit Ansible controller SSH] *******************************************
ok: [gpu02]
 
TASK [Permit bastion SSH] ******************************************************
ok: [gpu02]
 
TASK [Deny incoming traffic by default] ****************************************
ok: [gpu02]
 
TASK [Enable host firewall] ****************************************************
ok: [gpu02]
 
TASK [Enable time synchronization] *********************************************
ok: [gpu02]
 
TASK [Enable audit daemon] *****************************************************
ok: [gpu02]
 
PLAY [Ubuntu secure baseline] **************************************************
 
TASK [Gathering Facts] *********************************************************
ok: [gpu03]
 
TASK [Verify approved Ubuntu version] ******************************************
ok: [gpu03] => {
    "changed": false,
    "msg": "All assertions passed"
}
 
TASK [Install baseline packages] ***********************************************
ok: [gpu03]
 
TASK [Configure SSH security policy] *******************************************
ok: [gpu03]
 
TASK [Remove unmanaged sshd drop-in files] *************************************
ok: [gpu03]
 
TASK [Permit Ansible controller SSH] *******************************************
ok: [gpu03]
 
TASK [Permit bastion SSH] ******************************************************
ok: [gpu03]
 
TASK [Deny incoming traffic by default] ****************************************
ok: [gpu03]
 
TASK [Enable host firewall] ****************************************************
ok: [gpu03]
 
TASK [Enable time synchronization] *********************************************
ok: [gpu03]
 
TASK [Enable audit daemon] *****************************************************
ok: [gpu03]
 
PLAY [Ubuntu secure baseline] **************************************************
 
TASK [Gathering Facts] *********************************************************
ok: [gpu04]
 
TASK [Verify approved Ubuntu version] ******************************************
ok: [gpu04] => {
    "changed": false,
    "msg": "All assertions passed"
}
 
TASK [Install baseline packages] ***********************************************
ok: [gpu04]
 
TASK [Configure SSH security policy] *******************************************
ok: [gpu04]
 
TASK [Remove unmanaged sshd drop-in files] *************************************
ok: [gpu04]
 
TASK [Permit Ansible controller SSH] *******************************************
ok: [gpu04]
 
TASK [Permit bastion SSH] ******************************************************
ok: [gpu04]
 
TASK [Deny incoming traffic by default] ****************************************
ok: [gpu04]
 
TASK [Enable host firewall] ****************************************************
ok: [gpu04]
 
TASK [Enable time synchronization] *********************************************
ok: [gpu04]
 
TASK [Enable audit daemon] *****************************************************
ok: [gpu04]
 
PLAY [Ubuntu secure baseline] **************************************************
 
TASK [Gathering Facts] *********************************************************
ok: [storage01]
 
TASK [Verify approved Ubuntu version] ******************************************
ok: [storage01] => {
    "changed": false,
    "msg": "All assertions passed"
}
 
TASK [Install baseline packages] ***********************************************
ok: [storage01]
 
TASK [Configure SSH security policy] *******************************************
ok: [storage01]
 
TASK [Remove unmanaged sshd drop-in files] *************************************
ok: [storage01]
 
TASK [Permit Ansible controller SSH] *******************************************
ok: [storage01]
 
TASK [Permit bastion SSH] ******************************************************
ok: [storage01]
 
TASK [Deny incoming traffic by default] ****************************************
ok: [storage01]
 
TASK [Enable host firewall] ****************************************************
ok: [storage01]
 
TASK [Enable time synchronization] *********************************************
ok: [storage01]
 
TASK [Enable audit daemon] *****************************************************
ok: [storage01]
 
PLAY RECAP *********************************************************************
gpu01                      : ok=11    changed=0    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
gpu02                      : ok=11    changed=0    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
gpu03                      : ok=11    changed=0    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
gpu04                      : ok=11    changed=0    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
storage01                  : ok=11    changed=0    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
```
- Read the event log of every BMC once more, after the load.
- Generate the report.
- Read it.
```bash
ops@mgmt01:~/server-infrastructure$ cd ~/server-infrastructure
ops@mgmt01:~/server-infrastructure$ ./bin/bmc-health.sh all
== gpu01 (10.10.0.11)
Inlet Temp	22	OK
CPU1 Temp	41	OK
CPU2 Temp	42	OK
PS1 Status	OK
PS2 Status	OK
SEL: no entries above OK
== gpu02 (10.10.0.12)
Inlet Temp	23	OK
CPU1 Temp	42	OK
CPU2 Temp	43	OK
PS1 Status	OK
PS2 Status	OK
2026-11-10T05:52:11Z	Warning	Correctable memory error rate exceeded for DIMM_B4.
== gpu03 (10.10.0.13)
Inlet Temp	22	OK
CPU1 Temp	43	OK
CPU2 Temp	44	OK
PS1 Status	OK
PS2 Status	OK
2026-11-10T06:14:20Z	Critical	A bus fatal error was detected on a component at slot 5.
== gpu04 (10.10.0.14)
Inlet Temp	23	OK
CPU1 Temp	44	OK
CPU2 Temp	45	OK
PS1 Status	OK
PS2 Status	OK
2026-11-10T04:40:02Z	Warning	Drive 3 in disk drive bay 1 is reporting predictive failure.
== storage01 (10.10.0.31)
Inlet Temp	22	OK
CPU1 Temp	45	OK
CPU2 Temp	46	OK
PS1 Status	OK
PS2 Status	OK
SEL: no entries above OK
== mgmt01 (10.10.0.41)
Inlet Temp	23	OK
CPU1 Temp	46	OK
CPU2 Temp	47	OK
PS1 Status	OK
PS2 Status	OK
SEL: no entries above OK
ops@mgmt01:~/server-infrastructure$ ./bin/acceptance-report.sh
collected results for 5 servers
wrote reports/acceptance.md
 
gpu01      ACCEPTED
gpu02      REJECTED
gpu03      REJECTED
gpu04      REJECTED
storage01  ACCEPTED
ops@mgmt01:~/server-infrastructure$ cat reports/acceptance.md
# Acceptance report
 
Generated 2026-11-10 10:51 UTC from commit 7c41e9a by ops@mgmt01
 
| Server | BMC | CPU | Memory | Disks | GPU | Network | Software | Result |
|---|---|---|---|---|---|---|---|---|
| gpu01 | PASS | PASS | PASS | PASS | PASS | PASS | PASS | ACCEPTED |
| gpu02 | FAIL | PASS | FAIL | PASS | PASS | PASS | PASS | REJECTED |
| gpu03 | FAIL | PASS | PASS | PASS | FAIL | PASS | PASS | REJECTED |
| gpu04 | FAIL | PASS | PASS | FAIL | PASS | PASS | PASS | REJECTED |
| storage01 | PASS | PASS | PASS | PASS | N/A | PASS | PASS | ACCEPTED |
 
Benchmark figures in this lab are illustrative. A real report attaches the raw tool output per server.
```
- Gate 5: infrastructure verification
  - Hardware and software acceptance checklist · 2/7
    1. BMC sensors and event logs are clean on every server
    2. CPU and memory survive burn-in with zero error counters
    3. Every disk is healthy and performs as expected
    4. Every GPU passes diagnostics under load
    5. Network links run at design speed
    6. Installed versions match the pinned versions, no drift
    7. Acceptance report generated with every server ACCEPTED

### 83. Tests that must fail, tests that must pass

### 84. Lab: six blocked attempts, two successes
- Steps 6.1-6.4
  - Create a QOS that caps a user at two GPUs and refuses a job over the cap at submission (DenyOnLimit).
  - Create two project accounts and put mei in one of them.
  - Read back the associations, then the enforcement line that slurm.conf in the repository has carried since step 4.5.
```bash
ops@mgmt01:~/server-infrastructure$ sudo sacctmgr -i add qos research MaxTRESPerUser=gres/gpu=2 Flags=DenyOnLimit
 Adding QOS(s)
  research
 Settings
  Description    = research
  Flags          = DenyOnLimit
  MaxTRESPerUser = gres/gpu=2
ops@mgmt01:~/server-infrastructure$ sudo sacctmgr -i add account qm-test Description="acceptance test project" qos=research
 Adding Account(s)
  qm-test
 Settings
  Description     = acceptance
  Organization    = qm-test
 Associations
  A = qm-test      C = quill 
 Settings
  Parent        = root
ops@mgmt01:~/server-infrastructure$ sudo sacctmgr -i add account qm-search Description="manual search" qos=research
 Adding Account(s)
  qm-search
 Settings
  Description     = manual
  Organization    = qm-search
 Associations
  A = qm-search      C = quill 
 Settings
  Parent        = root
ops@mgmt01:~/server-infrastructure$ sudo sacctmgr -i add user mei account=qm-test
 Adding User(s)
  mei
 Associations =
  U = mei  A = qm-test     C = quill 
 Non Default Settings
ops@mgmt01:~/server-infrastructure$ sacctmgr show assoc format=account,user,qos,maxtrespu
   Account       User        QOS   GrpTRES MaxTRESPU
---------- ---------- ---------- --------- ---------
      root                normal                    
   qm-test              research
   qm-test        mei   research           gres/gpu=2
 qm-search              research
```
- From the researcher workstation: try the BMC and SSH.
- From a compute node: try the Internet by name and by address.
- From mgmt01: try root, then a password login.
```bash
# From research workstation
mei@ws-research01:~$ curl --connect-timeout 5 --cacert /etc/pki/bmc-ca.pem -I https://10.10.0.11 # must fail
curl: (28) Failed to connect to 10.10.0.11 port 443 after 5002 ms: Timeout was reached
# ✓ PASS (negative test): refused as required. the switch ACL RESEARCH_IN drops research-to-BMC traffic, so the connection times out.
mei@ws-research01:~$ ssh mei@10.20.0.11 # must fail
ssh: connect to host 10.20.0.11 port 22: Connection timed out
# ✓ PASS (negative test): refused as required. the same ACL drops TCP 22 from the research network to compute nodes; researchers reach nodes only through Slurm.
# mgmt01
ops@mgmt01:~/server-infrastructure$ ansible -i inventories/production.ini gpu01 -m ansible.builtin.command -a "curl --connect-timeout 5 -I https://pypi.org"
gpu01 | FAILED | rc=6 >>
curl: (6) Could not resolve host: pypi.org
# ✓ PASS (negative test): refused as required. the internal DNS does not resolve public names (curl error 6).
ops@mgmt01:~/server-infrastructure$ ansible -i inventories/production.ini gpu01 -m ansible.builtin.command -a "curl --connect-timeout 5 -I https://151.101.0.223"
gpu01 | FAILED | rc=28 >>
curl: (28) Failed to connect to 151.101.0.223 port 443 after 5002 ms: Timeout was reached
# ✓ PASS (negative test): refused as required. the compute network has no route to the Internet, so a public address times out (curl error 28).
ops@mgmt01:~/server-infrastructure$ ssh root@10.20.0.11
root@10.20.0.11: Permission denied (publickey).
# ✓ PASS (negative test): refused as required. sshd has PermitRootLogin no and root holds no key.
ops@mgmt01:~/server-infrastructure$ ssh -o PubkeyAuthentication=no -o PreferredAuthentications=password ubuntu@10.20.0.11
ubuntu@10.20.0.11: Permission denied (publickey).
# ✓ PASS (negative test): refused as required. sshd has PasswordAuthentication no; only keys are accepted.
```
- From the admin laptop, log in to the bastion with your - personal account.
- Enter the six-digit code from the authenticator.
- From the researcher workstation, run a one-GPU job.
```bash
sre@sre-laptop:~/iso$ ssh n.admin@10.20.0.5
(n.admin@10.20.0.5) Verification code: 
482913
Authorized access only. This session is recorded (session id 7f3a91c2).
Last login: Mon Nov  9 08:14:51 2026 from 10.10.0.100
n.admin@gw01:~$ 
```
- As the researcher: list the projects, read your own, try the other one.
- Ask for three GPUs with a two-GPU quota.
- As the admin, with sudo, try to list a project.
```bash
# research workstation
mei@ws-research01:~$ srun ls -l /mnt/research
total 8
drwxrws--- 3 root qm-search 4096 Nov 10 05:02 qm-search
drwxrws--- 3 root qm-test 4096 Nov 10 05:02 qm-test
mei@ws-research01:~$ srun cat /mnt/research/qm-test/README.md
Project qm-test: acceptance test project
Synthetic sample data only in this lab. Members: mei
mei@ws-research01:~$ srun ls /mnt/research/qm-search
ls: cannot open directory '/mnt/research/qm-search': Permission denied
mei@ws-research01:~$ srun --gres=gpu:3 nvidia-smi -L
srun: error: Unable to allocate resources: Job violates accounting/QOS policy (job submit limit, user's size and/or time limits)
# mgmt01
ops@mgmt01:~/server-infrastructure$ cd ~/server-infrastructure
ops@mgmt01:~/server-infrastructure$ ansible -i inventories/production.ini gpu01 -b -m ansible.builtin.command -a "ls /mnt/research/qm-search"
gpu01 | FAILED | rc=2 >>
ls: cannot open directory '/mnt/research/qm-search': Permission denied
```

### 85. Drift, change and restore
- What if someone changed gpu02, without updating git
- Drift check -> next check
  - When change found, update git after review

### 86. Lab: a quiet fix caught, a change done right, a restore
- Step 6.5-6.8 & Gate 6
  - Log in to gpu02 and drop a file that re-enables password login.
  - Dry-run the baseline: it must report the difference.
  - Run the baseline for real, then dry-run again.
```bash
ops@mgmt01:~/server-infrastructure$ ssh ubuntu@10.20.0.12
Welcome to Ubuntu 24.04.3 LTS (GNU/Linux 6.8.0-87-generic x86_64)
 
 * Documentation:  https://help.ubuntu.com
 
  System information as of Tue, 10 Nov 2026 14:07:38 UTC
 
  System load:  0.08               Processes:             612
  Usage of /:   0.9% of 879.05GB   Users logged in:       0
  Memory usage: 1%                 IPv4 address for eno1.20: 10.20.0.12
 
Last login: never
ubuntu@gpu02:~$ echo "PasswordAuthentication yes" | sudo tee /etc/ssh/sshd_config.d/00-debug.conf
PasswordAuthentication yes
ubuntu@gpu02:~$ sudo sshd -T | grep passwordauthentication
passwordauthentication yes
ubuntu@gpu02:~$ exit
logout
Connection to 10.20.0.12 closed.
ops@mgmt01:~/server-infrastructure$ cd ~/server-infrastructure
ops@mgmt01:~/server-infrastructure$ ansible-playbook -i inventories/production.ini playbooks/baseline.yml --check --diff
 
PLAY [Ubuntu secure baseline] **************************************************
 
TASK [Gathering Facts] *********************************************************
ok: [gpu01]
 
TASK [Verify approved Ubuntu version] ******************************************
ok: [gpu01] => {
    "changed": false,
    "msg": "All assertions passed"
}
 
TASK [Install baseline packages] ***********************************************
ok: [gpu01]
 
TASK [Configure SSH security policy] *******************************************
ok: [gpu01]
 
TASK [Remove unmanaged sshd drop-in files] *************************************
ok: [gpu01]
 
TASK [Permit Ansible controller SSH] *******************************************
ok: [gpu01]
 
TASK [Permit bastion SSH] ******************************************************
ok: [gpu01]
 
TASK [Deny incoming traffic by default] ****************************************
ok: [gpu01]
 
TASK [Enable host firewall] ****************************************************
ok: [gpu01]
 
TASK [Enable time synchronization] *********************************************
ok: [gpu01]
 
TASK [Enable audit daemon] *****************************************************
ok: [gpu01]
 
PLAY [Ubuntu secure baseline] **************************************************
 
TASK [Gathering Facts] *********************************************************
ok: [gpu02]
 
TASK [Verify approved Ubuntu version] ******************************************
ok: [gpu02] => {
    "changed": false,
    "msg": "All assertions passed"
}
 
TASK [Install baseline packages] ***********************************************
ok: [gpu02]
 
TASK [Configure SSH security policy] *******************************************
ok: [gpu02]
 
TASK [Remove unmanaged sshd drop-in files] *************************************
--- before
+++ after
@@ -1,1 +0,0 @@
-/etc/ssh/sshd_config.d/00-debug.conf (unmanaged file)
 
changed: [gpu02]
 
RUNNING HANDLER [Validate sshd] ************************************************
ok: [gpu02]
 
RUNNING HANDLER [Reload sshd] **************************************************
changed: [gpu02]
 
TASK [Permit Ansible controller SSH] *******************************************
ok: [gpu02]
 
TASK [Permit bastion SSH] ******************************************************
ok: [gpu02]
 
TASK [Deny incoming traffic by default] ****************************************
ok: [gpu02]
 
TASK [Enable host firewall] ****************************************************
ok: [gpu02]
 
TASK [Enable time synchronization] *********************************************
ok: [gpu02]
 
TASK [Enable audit daemon] *****************************************************
ok: [gpu02]
 
PLAY [Ubuntu secure baseline] **************************************************
 
TASK [Gathering Facts] *********************************************************
ok: [gpu03]
 
TASK [Verify approved Ubuntu version] ******************************************
ok: [gpu03] => {
    "changed": false,
    "msg": "All assertions passed"
}
 
TASK [Install baseline packages] ***********************************************
ok: [gpu03]
 
TASK [Configure SSH security policy] *******************************************
ok: [gpu03]
 
TASK [Remove unmanaged sshd drop-in files] *************************************
ok: [gpu03]
 
TASK [Permit Ansible controller SSH] *******************************************
ok: [gpu03]
 
TASK [Permit bastion SSH] ******************************************************
ok: [gpu03]
 
TASK [Deny incoming traffic by default] ****************************************
ok: [gpu03]
 
TASK [Enable host firewall] ****************************************************
ok: [gpu03]
 
TASK [Enable time synchronization] *********************************************
ok: [gpu03]
 
TASK [Enable audit daemon] *****************************************************
ok: [gpu03]
 
PLAY [Ubuntu secure baseline] **************************************************
 
TASK [Gathering Facts] *********************************************************
ok: [gpu04]
 
TASK [Verify approved Ubuntu version] ******************************************
ok: [gpu04] => {
    "changed": false,
    "msg": "All assertions passed"
}
 
TASK [Install baseline packages] ***********************************************
ok: [gpu04]
 
TASK [Configure SSH security policy] *******************************************
ok: [gpu04]
 
TASK [Remove unmanaged sshd drop-in files] *************************************
ok: [gpu04]
 
TASK [Permit Ansible controller SSH] *******************************************
ok: [gpu04]
 
TASK [Permit bastion SSH] ******************************************************
ok: [gpu04]
 
TASK [Deny incoming traffic by default] ****************************************
ok: [gpu04]
 
TASK [Enable host firewall] ****************************************************
ok: [gpu04]
 
TASK [Enable time synchronization] *********************************************
ok: [gpu04]
 
TASK [Enable audit daemon] *****************************************************
ok: [gpu04]
 
PLAY [Ubuntu secure baseline] **************************************************
 
TASK [Gathering Facts] *********************************************************
ok: [storage01]
 
TASK [Verify approved Ubuntu version] ******************************************
ok: [storage01] => {
    "changed": false,
    "msg": "All assertions passed"
}
 
TASK [Install baseline packages] ***********************************************
ok: [storage01]
 
TASK [Configure SSH security policy] *******************************************
ok: [storage01]
 
TASK [Remove unmanaged sshd drop-in files] *************************************
ok: [storage01]
 
TASK [Permit Ansible controller SSH] *******************************************
ok: [storage01]
 
TASK [Permit bastion SSH] ******************************************************
ok: [storage01]
 
TASK [Deny incoming traffic by default] ****************************************
ok: [storage01]
 
TASK [Enable host firewall] ****************************************************
ok: [storage01]
 
TASK [Enable time synchronization] *********************************************
ok: [storage01]
 
TASK [Enable audit daemon] *****************************************************
ok: [storage01]
 
PLAY RECAP *********************************************************************
gpu01                      : ok=11    changed=0    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
gpu02                      : ok=13    changed=2    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
gpu03                      : ok=11    changed=0    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
gpu04                      : ok=11    changed=0    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
storage01                  : ok=11    changed=0    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
 
ops@mgmt01:~/server-infrastructure$ ansible-playbook -i inventories/production.ini playbooks/baseline.yml
 
PLAY [Ubuntu secure baseline] **************************************************
 
TASK [Gathering Facts] *********************************************************
ok: [gpu01]
 
TASK [Verify approved Ubuntu version] ******************************************
ok: [gpu01] => {
    "changed": false,
    "msg": "All assertions passed"
}
 
TASK [Install baseline packages] ***********************************************
ok: [gpu01]
 
TASK [Configure SSH security policy] *******************************************
ok: [gpu01]
 
TASK [Remove unmanaged sshd drop-in files] *************************************
ok: [gpu01]
 
TASK [Permit Ansible controller SSH] *******************************************
ok: [gpu01]
 
TASK [Permit bastion SSH] ******************************************************
ok: [gpu01]
 
TASK [Deny incoming traffic by default] ****************************************
ok: [gpu01]
 
TASK [Enable host firewall] ****************************************************
ok: [gpu01]
 
TASK [Enable time synchronization] *********************************************
ok: [gpu01]
 
TASK [Enable audit daemon] *****************************************************
ok: [gpu01]
 
PLAY [Ubuntu secure baseline] **************************************************
 
TASK [Gathering Facts] *********************************************************
ok: [gpu02]
 
TASK [Verify approved Ubuntu version] ******************************************
ok: [gpu02] => {
    "changed": false,
    "msg": "All assertions passed"
}
 
TASK [Install baseline packages] ***********************************************
ok: [gpu02]
 
TASK [Configure SSH security policy] *******************************************
ok: [gpu02]
 
TASK [Remove unmanaged sshd drop-in files] *************************************
changed: [gpu02]
 
RUNNING HANDLER [Validate sshd] ************************************************
ok: [gpu02]
 
RUNNING HANDLER [Reload sshd] **************************************************
changed: [gpu02]
 
TASK [Permit Ansible controller SSH] *******************************************
ok: [gpu02]
 
TASK [Permit bastion SSH] ******************************************************
ok: [gpu02]
 
TASK [Deny incoming traffic by default] ****************************************
ok: [gpu02]
 
TASK [Enable host firewall] ****************************************************
ok: [gpu02]
 
TASK [Enable time synchronization] *********************************************
ok: [gpu02]
 
TASK [Enable audit daemon] *****************************************************
ok: [gpu02]
 
PLAY [Ubuntu secure baseline] **************************************************
 
TASK [Gathering Facts] *********************************************************
ok: [gpu03]
 
TASK [Verify approved Ubuntu version] ******************************************
ok: [gpu03] => {
    "changed": false,
    "msg": "All assertions passed"
}
 
TASK [Install baseline packages] ***********************************************
ok: [gpu03]
 
TASK [Configure SSH security policy] *******************************************
ok: [gpu03]
 
TASK [Remove unmanaged sshd drop-in files] *************************************
ok: [gpu03]
 
TASK [Permit Ansible controller SSH] *******************************************
ok: [gpu03]
 
TASK [Permit bastion SSH] ******************************************************
ok: [gpu03]
 
TASK [Deny incoming traffic by default] ****************************************
ok: [gpu03]
 
TASK [Enable host firewall] ****************************************************
ok: [gpu03]
 
TASK [Enable time synchronization] *********************************************
ok: [gpu03]
 
TASK [Enable audit daemon] *****************************************************
ok: [gpu03]
 
PLAY [Ubuntu secure baseline] **************************************************
 
TASK [Gathering Facts] *********************************************************
ok: [gpu04]
 
TASK [Verify approved Ubuntu version] ******************************************
ok: [gpu04] => {
    "changed": false,
    "msg": "All assertions passed"
}
 
TASK [Install baseline packages] ***********************************************
ok: [gpu04]
 
TASK [Configure SSH security policy] *******************************************
ok: [gpu04]
 
TASK [Remove unmanaged sshd drop-in files] *************************************
ok: [gpu04]
 
TASK [Permit Ansible controller SSH] *******************************************
ok: [gpu04]
 
TASK [Permit bastion SSH] ******************************************************
ok: [gpu04]
 
TASK [Deny incoming traffic by default] ****************************************
ok: [gpu04]
 
TASK [Enable host firewall] ****************************************************
ok: [gpu04]
 
TASK [Enable time synchronization] *********************************************
ok: [gpu04]
 
TASK [Enable audit daemon] *****************************************************
ok: [gpu04]
 
PLAY [Ubuntu secure baseline] **************************************************
 
TASK [Gathering Facts] *********************************************************
ok: [storage01]
 
TASK [Verify approved Ubuntu version] ******************************************
ok: [storage01] => {
    "changed": false,
    "msg": "All assertions passed"
}
 
TASK [Install baseline packages] ***********************************************
ok: [storage01]
 
TASK [Configure SSH security policy] *******************************************
ok: [storage01]
 
TASK [Remove unmanaged sshd drop-in files] *************************************
ok: [storage01]
 
TASK [Permit Ansible controller SSH] *******************************************
ok: [storage01]
 
TASK [Permit bastion SSH] ******************************************************
ok: [storage01]
 
TASK [Deny incoming traffic by default] ****************************************
ok: [storage01]
 
TASK [Enable host firewall] ****************************************************
ok: [storage01]
 
TASK [Enable time synchronization] *********************************************
ok: [storage01]
 
TASK [Enable audit daemon] *****************************************************
ok: [storage01]
 
PLAY RECAP *********************************************************************
gpu01                      : ok=11    changed=0    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
gpu02                      : ok=13    changed=2    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
gpu03                      : ok=11    changed=0    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
gpu04                      : ok=11    changed=0    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
storage01                  : ok=11    changed=0    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
```
- Make the change on a branch, stage only the file you changed, commit and push it.
- On the Change screen: get both reviews, then merge.
- Pull main, drain the canary and check it (sinfo, time sync), apply, resume, then roll out.
```bash
ops@mgmt01:~/server-infrastructure$ cd ~/server-infrastructure
ops@mgmt01:~/server-infrastructure$ git checkout -b chg-1112-backup-ntp
Switched to a new branch 'chg-1112-backup-ntp'
ops@mgmt01:~/server-infrastructure$ echo "ntp_server_backup: 10.20.0.124" >> group_vars/all.yml
ops@mgmt01:~/server-infrastructure$ git diff
diff --git a/group_vars/all.yml b/group_vars/all.yml
index 3b1f0a2..9c4d7e1 100644
--- a/group_vars/all.yml
+++ b/group_vars/all.yml
@@ -4,3 +4,4 @@
 bastion_ip: 10.20.0.5
 ntp_server: 10.20.0.123
 syslog_server: 10.20.0.60
+ntp_server_backup: 10.20.0.124
ops@mgmt01:~/server-infrastructure$ git add group_vars/all.yml
ops@mgmt01:~/server-infrastructure$ git commit -m "time: add backup NTP source (CHG-2026-1112)"
[chg-1112-backup-ntp e41b7d2] time: add backup NTP source (CHG-2026-1112)
 1 file changed, 1 insertion(+)
ops@mgmt01:~/server-infrastructure$ git push -u origin chg-1112-backup-ntp
Enumerating objects: 7, done.
Writing objects: 100% (4/4), 412 bytes | 412.00 KiB/s, done.
remote: 
remote: To create a merge request for chg-1112-backup-ntp, visit:
remote:   https://git.lab.internal/infra/server-infrastructure/-/merge_requests/new?merge_request%5Bsource_branch%5D=chg-1112-backup-ntp
remote: 
To git.lab.internal:infra/server-infrastructure.git
 * [new branch]      chg-1112-backup-ntp -> chg-1112-backup-ntp
branch 'chg-1112-backup-ntp' set up to track 'origin/chg-1112-backup-ntp'.
## 
# Handle git pull request
ops@mgmt01:~/server-infrastructure$ git checkout main
Switched to branch 'main'
Your branch is up to date with 'origin/main'.
ops@mgmt01:~/server-infrastructure$ git pull
remote: Enumerating objects: 5, done.
Updating 7c41e9a..e41b7d2
Fast-forward
 group_vars/all.yml | 1 +
 1 file changed, 1 insertion(+)
ops@mgmt01:~/server-infrastructure$ sudo scontrol update nodename=gpu01 state=drain reason="CHG-2026-1112"
ops@mgmt01:~/server-infrastructure$ sinfo
PARTITION AVAIL  TIMELIMIT  NODES  STATE NODELIST
gpu*         up 2-00:00:00      1  drain gpu01
gpu*         up 2-00:00:00      3   idle gpu[02-04]
ops@mgmt01:~/server-infrastructure$ ansible -i inventories/production.ini gpu01 -m ansible.builtin.command -a "chronyc tracking"
gpu01 | CHANGED | rc=0 >>
Reference ID    : 0A14007B (ntp1.lab.internal)
Stratum         : 3
System time     : 0.000012431 seconds fast of NTP time
Leap status     : Normal
ops@mgmt01:~/server-infrastructure$ ansible-playbook -i inventories/production.ini playbooks/baseline.yml --limit gpu01
 
PLAY [Ubuntu secure baseline] **************************************************
 
TASK [Gathering Facts] *********************************************************
ok: [gpu01]
 
TASK [Verify approved Ubuntu version] ******************************************
ok: [gpu01] => {
    "changed": false,
    "msg": "All assertions passed"
}
 
TASK [Install baseline packages] ***********************************************
ok: [gpu01]
 
TASK [Configure SSH security policy] *******************************************
ok: [gpu01]
 
TASK [Remove unmanaged sshd drop-in files] *************************************
ok: [gpu01]
 
TASK [Permit Ansible controller SSH] *******************************************
ok: [gpu01]
 
TASK [Permit bastion SSH] ******************************************************
ok: [gpu01]
 
TASK [Deny incoming traffic by default] ****************************************
ok: [gpu01]
 
TASK [Enable host firewall] ****************************************************
ok: [gpu01]
 
TASK [Enable time synchronization] *********************************************
changed: [gpu01]
 
TASK [Enable audit daemon] *****************************************************
ok: [gpu01]
 
PLAY RECAP *********************************************************************
gpu01                      : ok=11    changed=1    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
 
ops@mgmt01:~/server-infrastructure$ sudo scontrol update nodename=gpu01 state=resume
ops@mgmt01:~/server-infrastructure$ ansible-playbook -i inventories/production.ini playbooks/baseline.yml
 
PLAY [Ubuntu secure baseline] **************************************************
 
TASK [Gathering Facts] *********************************************************
ok: [gpu01]
 
TASK [Verify approved Ubuntu version] ******************************************
ok: [gpu01] => {
    "changed": false,
    "msg": "All assertions passed"
}
 
TASK [Install baseline packages] ***********************************************
ok: [gpu01]
 
TASK [Configure SSH security policy] *******************************************
ok: [gpu01]
 
TASK [Remove unmanaged sshd drop-in files] *************************************
ok: [gpu01]
 
TASK [Permit Ansible controller SSH] *******************************************
ok: [gpu01]
 
TASK [Permit bastion SSH] ******************************************************
ok: [gpu01]
 
TASK [Deny incoming traffic by default] ****************************************
ok: [gpu01]
 
TASK [Enable host firewall] ****************************************************
ok: [gpu01]
 
TASK [Enable time synchronization] *********************************************
ok: [gpu01]
 
TASK [Enable audit daemon] *****************************************************
ok: [gpu01]
 
PLAY [Ubuntu secure baseline] **************************************************
 
TASK [Gathering Facts] *********************************************************
ok: [gpu02]
 
TASK [Verify approved Ubuntu version] ******************************************
ok: [gpu02] => {
    "changed": false,
    "msg": "All assertions passed"
}
 
TASK [Install baseline packages] ***********************************************
ok: [gpu02]
 
TASK [Configure SSH security policy] *******************************************
ok: [gpu02]
 
TASK [Remove unmanaged sshd drop-in files] *************************************
ok: [gpu02]
 
TASK [Permit Ansible controller SSH] *******************************************
ok: [gpu02]
 
TASK [Permit bastion SSH] ******************************************************
ok: [gpu02]
 
TASK [Deny incoming traffic by default] ****************************************
ok: [gpu02]
 
TASK [Enable host firewall] ****************************************************
ok: [gpu02]
 
TASK [Enable time synchronization] *********************************************
changed: [gpu02]
 
TASK [Enable audit daemon] *****************************************************
ok: [gpu02]
 
PLAY [Ubuntu secure baseline] **************************************************
 
TASK [Gathering Facts] *********************************************************
ok: [gpu03]
 
TASK [Verify approved Ubuntu version] ******************************************
ok: [gpu03] => {
    "changed": false,
    "msg": "All assertions passed"
}
 
TASK [Install baseline packages] ***********************************************
ok: [gpu03]
 
TASK [Configure SSH security policy] *******************************************
ok: [gpu03]
 
TASK [Remove unmanaged sshd drop-in files] *************************************
ok: [gpu03]
 
TASK [Permit Ansible controller SSH] *******************************************
ok: [gpu03]
 
TASK [Permit bastion SSH] ******************************************************
ok: [gpu03]
 
TASK [Deny incoming traffic by default] ****************************************
ok: [gpu03]
 
TASK [Enable host firewall] ****************************************************
ok: [gpu03]
 
TASK [Enable time synchronization] *********************************************
changed: [gpu03]
 
TASK [Enable audit daemon] *****************************************************
ok: [gpu03]
 
PLAY [Ubuntu secure baseline] **************************************************
 
TASK [Gathering Facts] *********************************************************
ok: [gpu04]
 
TASK [Verify approved Ubuntu version] ******************************************
ok: [gpu04] => {
    "changed": false,
    "msg": "All assertions passed"
}
 
TASK [Install baseline packages] ***********************************************
ok: [gpu04]
 
TASK [Configure SSH security policy] *******************************************
ok: [gpu04]
 
TASK [Remove unmanaged sshd drop-in files] *************************************
ok: [gpu04]
 
TASK [Permit Ansible controller SSH] *******************************************
ok: [gpu04]
 
TASK [Permit bastion SSH] ******************************************************
ok: [gpu04]
 
TASK [Deny incoming traffic by default] ****************************************
ok: [gpu04]
 
TASK [Enable host firewall] ****************************************************
ok: [gpu04]
 
TASK [Enable time synchronization] *********************************************
changed: [gpu04]
 
TASK [Enable audit daemon] *****************************************************
ok: [gpu04]
 
PLAY [Ubuntu secure baseline] **************************************************
 
TASK [Gathering Facts] *********************************************************
ok: [storage01]
 
TASK [Verify approved Ubuntu version] ******************************************
ok: [storage01] => {
    "changed": false,
    "msg": "All assertions passed"
}
 
TASK [Install baseline packages] ***********************************************
ok: [storage01]
 
TASK [Configure SSH security policy] *******************************************
ok: [storage01]
 
TASK [Remove unmanaged sshd drop-in files] *************************************
ok: [storage01]
 
TASK [Permit Ansible controller SSH] *******************************************
ok: [storage01]
 
TASK [Permit bastion SSH] ******************************************************
ok: [storage01]
 
TASK [Deny incoming traffic by default] ****************************************
ok: [storage01]
 
TASK [Enable host firewall] ****************************************************
ok: [storage01]
 
TASK [Enable time synchronization] *********************************************
changed: [storage01]
 
TASK [Enable audit daemon] *****************************************************
ok: [storage01]
 
PLAY RECAP *********************************************************************
gpu01                      : ok=11    changed=0    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
gpu02                      : ok=11    changed=1    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
gpu03                      : ok=11    changed=1    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
gpu04                      : ok=11    changed=1    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
storage01                  : ok=11    changed=1    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
```
- Read what the test does.
- Run it.
```bash
ops@mgmt01:~/server-infrastructure$ cd ~/server-infrastructure
ops@mgmt01:~/server-infrastructure$ cat bin/restore-test.sh
#!/usr/bin/env bash
# Prove that the backups can be restored. A backup that was never restored is a hope, not a backup.
set -euo pipefail
# 1. MAAS database: restore last night's dump into a scratch database and count machines
sudo -u postgres createdb maasdb_restoretest
sudo -u postgres pg_restore -d maasdb_restoretest /backup/mgmt01/maasdb-$(date +%F).dump
sudo -u postgres psql -d maasdb_restoretest -Atc "select count(*) from maasserver_node where node_type=0"
sudo -u postgres dropdb maasdb_restoretest
# 2. Git repository: verify the mirror bundle
git bundle verify /backup/git/server-infrastructure.bundle
# 3. Project data: restore one file from the storage snapshot and compare checksums
restic -r sftp:backup01:/srv/restic/research restore latest --include /research/qm-test/README.md --target /tmp/restoretest
sha256sum /tmp/restoretest/research/qm-test/README.md
ops@mgmt01:~/server-infrastructure$ ./bin/restore-test.sh
[1/3] MAAS database
  pg_restore: restored /backup/mgmt01/maasdb-2026-11-10.dump into maasdb_restoretest (41 MB)
  machines in restored database: 5 (live: 5)                         OK
  scratch database dropped
[2/3] Git repository
  /backup/git/server-infrastructure.bundle is okay
  The bundle records a complete history.                             OK
[3/3] Project data
  restic: restoring <Snapshot 9c1f04ab of [/research] at 2026-11-10 01:00:03 UTC> to /tmp/restoretest
  restored 1 file, 131 B
  sha256 matches the live file                                       OK
 
restore test passed: 3/3. Recorded in /var/log/restore-test.log
```
- Build the evidence pack.
- Read the Handover screen.
```bash
ops@mgmt01:~/server-infrastructure$ cd ~/server-infrastructure
ops@mgmt01:~/server-infrastructure$ ./bin/evidence-pack.sh
  ok       Network topology and IPAM
  ok       Asset inventory and firmware baseline
  ok       MAAS configuration and image manifest
  ok       Ansible repository and execution records
  ok       IAM / RBAC matrix
  ok       Firewall rules and access matrix
  ok       Security acceptance results
  ok       Monitoring and alert runbook
  ok       Backup and restore procedures
  ok       Change and rollback procedures
  ok       Hardware acceptance report
 
handover-2026-11-10.tar.gz written (11 documents), detached signature handover-2026-11-10.tar.gz.sig
```
- Copy the reviewed configuration from Git to gw01.
- Install WireGuard and generate the gateway key on the gateway itself.
- Put the files in place with the right mode, enable forwarding, start the interface.
- Check: interface, listening port, service state.
```bash
ops@mgmt01:~/server-infrastructure$ cat files/wireguard/wg0.conf
# Managed from Git: files/wireguard/wg0.conf plus one [Peer] block per approved user (bin/vpn-peer.sh)
[Interface]
Address = 10.99.0.1/24
ListenPort = 51820
# the private key stays in its own root-only file and never enters Git or this file
PostUp = wg set %i private-key /etc/wireguard/server.key
# clients may reach the bastion, the DNS resolver and the web portal, nothing else
PostUp = nft -f /etc/wireguard/wg0.nft
PostDown = nft delete table inet wgfilter
ops@mgmt01:~/server-infrastructure$ cat files/wireguard/wg0.nft
#!/usr/sbin/nft -f
# What a VPN client may reach. Everything else from wg0 is dropped.
table inet wgfilter {
  chain forward {
    type filter hook forward priority filter; policy accept;
    iifname "wg0" ip daddr 10.20.0.53 udp dport 53 accept
    iifname "wg0" ip daddr 10.20.0.53 tcp dport 53 accept
    iifname "wg0" ip daddr 10.30.0.60 tcp dport 443 accept
    iifname "wg0" ct state established,related accept
    iifname "wg0" counter drop
  }
  chain postrouting {
    type nat hook postrouting priority srcnat; policy accept;
    iifname "wg0" oifname "enp5s0" masquerade
  }
}
ops@mgmt01:~/server-infrastructure$ scp files/wireguard/wg0.conf files/wireguard/wg0.nft ubuntu@gw01:/tmp/
wg0.conf                                     100%  512   1.1MB/s   00:00
wg0.nft                                      100%  648   1.4MB/s   00:00
ops@mgmt01:~/server-infrastructure$ ssh ubuntu@gw01.lab.internal
Welcome to Ubuntu 24.04.3 LTS (GNU/Linux 6.8.0-87-generic x86_64)
 
 * Documentation:  https://help.ubuntu.com
ubuntu@gw01:~$ sudo apt install -y wireguard
Reading package lists... Done
Building dependency tree... Done
Reading state information... Done
The following additional packages will be installed:
  wireguard-tools
Suggested packages:
  openresolv | resolvconf
The following NEW packages will be installed:
  wireguard wireguard-tools
0 upgraded, 2 newly installed, 0 to remove and 0 not upgraded.
Need to get 92.3 kB of archives.
After this operation, 345 kB of additional disk space will be used.
Get:1 http://mirror.lab.internal/ubuntu noble/main amd64 wireguard-tools amd64 1.0.20210914-1ubuntu4 [89.1 kB]
Get:2 http://mirror.lab.internal/ubuntu noble/universe amd64 wireguard all 1.0.20210914-1ubuntu4 [3,086 B]
Fetched 92.3 kB in 0s (412 kB/s)
Selecting previously unselected package wireguard-tools.
Setting up wireguard-tools (1.0.20210914-1ubuntu4) ...
Setting up wireguard (1.0.20210914-1ubuntu4) ...
Processing triggers for man-db (2.12.0-4build2) ...
ubuntu@gw01:~$ wg genkey | sudo tee /etc/wireguard/server.key | wg pubkey | sudo tee /etc/wireguard/server.pub
OjkC++7EZmo0LXuEWPDBZXxIuKBqucB4Ukil71U5xnd=
ubuntu@gw01:~$ sudo chmod 600 /etc/wireguard/server.key
chmod: command not found
ubuntu@gw01:~$ sudo install -m 600 /tmp/wg0.conf /etc/wireguard/wg0.conf
ubuntu@gw01:~$ sudo install -m 600 /tmp/wg0.nft /etc/wireguard/wg0.nft
ubuntu@gw01:~$ echo "net.ipv4.ip_forward=1" | sudo tee /etc/sysctl.d/99-wireguard.conf
net.ipv4.ip_forward=1
ubuntu@gw01:~$ sudo sysctl --system
* Applying /usr/lib/sysctl.d/10-apparmor.conf ...
* Applying /etc/sysctl.d/10-console-messages.conf ...
* Applying /etc/sysctl.d/10-kernel-hardening.conf ...
* Applying /usr/lib/sysctl.d/50-pid-max.conf ...
* Applying /etc/sysctl.d/99-wireguard.conf ...
* Applying /etc/sysctl.conf ...
kernel.printk = 4 4 1 7
kernel.kptr_restrict = 1
kernel.pid_max = 4194304
net.ipv4.ip_forward = 1
ubuntu@gw01:~$ sudo systemctl enable --now wg-quick@wg0
Created symlink /etc/systemd/system/multi-user.target.wants/wg-quick@wg0.service → /usr/lib/systemd/system/wg-quick@.service.
ubuntu@gw01:~$ sudo wg show
interface: wg0
  public key: OjkC++7EZmo0LXuEWPDBZXxIuKBqucB4Ukil71U5xnd=
  private key: (hidden)
  listening port: 51820
ubuntu@gw01:~$ ip -br addr
lo               UNKNOWN        127.0.0.1/8 ::1/128
enp5s0           UP             10.20.0.5/24 fe80::216:3eff:fe5a:054c/64
enp6s0           UP             192.0.2.10/24
wg0              UNKNOWN        10.99.0.1/24
ubuntu@gw01:~$ sudo ss -ulnp
Netid State  Recv-Q Send-Q Local Address:Port  Peer Address:Port Process
udp   UNCONN 0      0           0.0.0.0:51820          0.0.0.0:*
ubuntu@gw01:~$ systemctl status wg-quick@wg0
● wg-quick@wg0.service - WireGuard via wg-quick(8) for wg0
     Loaded: loaded (/usr/lib/systemd/system/wg-quick@.service; enabled; preset: enabled)
     Active: active (exited) since 2026-11-10 14:40:15 UTC; 30s ago
       Docs: man:wg-quick(8)
             man:wg(8)
             https://www.wireguard.com/
    Process: 2211 ExecStart=/usr/bin/wg-quick up wg0 (code=exited, status=0/SUCCESS)
   Main PID: 2211 (code=exited, status=0/SUCCESS)
        CPU: 41ms
 
Nov 10 14:40:15 gw01 wg-quick[2211]: [#] wg setconf wg0 /dev/fd/63
Nov 10 14:40:15 gw01 wg-quick[2211]: [#] ip -4 address add 10.99.0.1/24 dev wg0
Nov 10 14:40:15 gw01 wg-quick[2211]: [#] ip link set mtu 1420 up dev wg0
Nov 10 14:40:15 gw01 wg-quick[2211]: [#] wg set wg0 private-key /etc/wireguard/server.key
Nov 10 14:40:15 gw01 wg-quick[2211]: [#] nft -f /etc/wireguard/wg0.nft
Nov 10 14:40:15 gw01 systemd[1]: Finished wg-quick@wg0.service - WireGuard via wg-quick(8) for wg0.
ubuntu@gw01:~$ exit
logout
Connection to 10.20.0.5 closed.
```
- Gate 6: production acceptance
  - Security acceptance and handover checklist · 8/8
    1. Forbidden network paths are closed
    2. Logins follow policy
    3. Data is isolated per project, also from administrators
    4. The scheduler enforces the GPU quota
    5. A manual change outside Git is detected and removed
    6. A change went through review and left an audit trail
    7. Restore from backup was tested
    8. Handover documents are complete

### 87. Software with no internet: one path in
- For offline-cluster
  - Download from somewhere else -> transfer disk -> import01 -> package mirror
- The rules of the path
  - Only what the list allows
  - The list is reviewed like code
  - The disk is sealed
  - The disk travels one way  
- import01
  - Read-only, noexec
  - 1 signature: who wrote the list
  - 2 checksums: every file exact
  - 3 scan: known malware

### 88. Lab: both ends of the path, then a disk arrives
- Step M.1 and M.7
  - On download01: read the rules and the list of what may cross.
  - Prove download01 reaches the Internet.
  - On import01: read its notes, look at its routes.
  - Prove import01 cannot reach the Internet.
```bash
sre@import01:~$ cat README.md
# import01: inspection station
 
No Internet, no default route. The transfer disk is mounted read-only, with noexec.
Nothing is copied off the disk before the signed manifest verifies and the scan is clean.
The public key of download01 was installed here when the station was built, from paper, not from the disk.
sre@import01:~$ ip route
10.20.0.0/24 dev eno1 proto kernel scope link src 10.20.0.45
sre@import01:~$ curl -sI --connect-timeout 5 https://archive.ubuntu.com/ubuntu/dists/noble/InRelease
curl: (6) Could not resolve host: archive.ubuntu.com
# ✓ PASS (negative test): refused as required. import01 has no route and no name resolution for the outside.
sre@import01:~$ 
```
- See the disk arrive and mount it read-only, noexec.
- Try to publish before the checks: it is refused.
- Verify the signature on the manifest.
- Verify every file against the manifest.
- Scan for malware.
```bash
sre@import01:~$ lsblk
NAME     SIZE TYPE MOUNTPOINT    LABEL
sda    476.9G disk
├─sda1     1G part /boot/efi
└─sda2 475.9G part /
sre@import01:~$ sudo mount -o ro,noexec,nosuid,nodev /dev/sdb1 /mnt/transfer # make sure that read-only, no-exec
mount: /mnt/transfer: special device /dev/sdb1 does not exist.
sre@import01:~$ mount
sre@import01:~$ cd /mnt/transfer/2026-11-10
bash: cd: /mnt/transfer/2026-11-10: No such file or directory
sre@import01:~$ rsync -a apt/ mirror.lab.internal:/srv/mirror/lab/
rsync: refused by policy on import01: the delivery is not verified and scanned yet
# ✓ PASS (negative test): refused as required. nothing is published before the delivery is verified and scanned.
sre@import01:~$ gpg --verify MANIFEST.sha256.asc MANIFEST.sha256
gpg: can't open 'MANIFEST.sha256.asc': No such file or directory
gpg: verify signatures failed: No such file or directory
sre@import01:~$ sha256sum -c --quiet MANIFEST.sha256
sha256sum: MANIFEST.sha256: No such file or directory
sre@import01:~$ clamscan -r --infected .
 
----------- SCAN SUMMARY -----------
Known viruses: 8708412
Engine version: 1.4.3
Scanned directories: 1
Scanned files: 1
Infected files: 0
Data scanned: 0.00 MB
Data read: 0.00 MB (ratio 1.90:1)
Time: 20.000 sec (0 m 20 s)
Start Date: 2026:11:10 14:42:37
End Date:   2026:11:10 14:42:57
sre@import01:~$ 
```

### 89. Who may do what: roles, requests and the audit trail
- Four roles
  - Instrastructure admin: HW, systems
  - Researcher: Mei, runs jobs
  - Data custodian: Kofi, who reads which data
  - Security officer: Lena, reviews

### 90. Lab: four roles, a refused grant, an approved request, the audit report
- Steps 7.1, 7.3, 7.4 & 9.7
  - Look at the role switch at the top of the page and the matrix on the Projects tab.
  - As Researcher: check your identity.
  - As Infrastructure Admin: check yours.
```bash
mei@ws-research01:~$ id
uid=20417(mei) gid=20000(researchers) groups=20000(researchers),20117(qm-test)
#
ops@mgmt01:~/server-infrastructure$ whoami
ops
```
- As Data Custodian: register project qm-assist in the portal.
- As Infrastructure Admin: read the script and create the project.
- Check the group and the Slurm account.
```bash
ops@mgmt01:~/server-infrastructure$ cd ~/server-infrastructure
ops@mgmt01:~/server-infrastructure$ cat bin/project-create.sh
#!/usr/bin/env bash
# Create the technical objects for a project the Data Custodian has registered.
set -euo pipefail
P=$1
portal-cli project show "$P" --require registered          # refuses unknown projects
ipa group-add "$P" --desc="research project $P"
sudo sacctmgr -i add account "$P" Description="$P" qos=research
# One ZFS dataset per project: its own quota, its own snapshots, its own mount point.
ansible -i inventories/production.ini storage01 -b -m community.general.zfs \
  -a "name=tank/research/$P state=present extra_zfs_properties={quota: 2T}"
ansible -i inventories/production.ini storage01 -b -m ansible.builtin.file \
  -a "path=/research/$P state=directory owner=root group=$P mode=2770"
for u in $(portal-cli project show "$P" --field initial_members); do ./bin/grant-access.sh "$(portal-cli request find "$u" "$P")"; done
ops@mgmt01:~/server-infrastructure$ ./bin/project-create.sh qm-assist
portal: qm-assist registered by kofi, classification "Customer data: names and order numbers (synthetic in the lab)"
ipa: Added group "qm-assist" (GID 20131)
sacctmgr: Adding Account(s) qm-assist with QOS research
storage01 | CHANGED => dataset tank/research/qm-assist created, quota 2T
storage01 | CHANGED => /research/qm-assist root:qm-assist mode 2770
grant-access: REQ-0000 dev2 -> qm-assist (initial member)
ops@mgmt01:~/server-infrastructure$ ipa group-show qm-assist
  Group name: qm-assist
  Description: research project qm-assist
  GID: 20131
  Member users: dev2
ops@mgmt01:~/server-infrastructure$ sacctmgr show assoc format=account,user,qos,maxtrespu
   Account       User        QOS   GrpTRES MaxTRESPU
---------- ---------- ---------- --------- ---------
      root                normal                    
   qm-test              research
   qm-test        mei   research           gres/gpu=2
 qm-search              research
 qm-assist              research
 qm-assist       dev2   research           gres/gpu=2
```
- As Researcher: try a job on qm-assist.
- As Researcher: file an access request in the portal.
- As Infrastructure Admin: try to grant it before anyone approved it.
```bash
mei@ws-research01:~$ srun -A qm-assist ls /mnt/research/qm-assist
srun: error: Unable to allocate resources: Invalid account or account/partition combination specified
# mgmt01
ops@mgmt01:~/server-infrastructure$ cd ~/server-infrastructure
ops@mgmt01:~/server-infrastructure$ ./bin/grant-access.sh REQ-0000
portal-cli: request REQ-0000 is "provisioned", not approved. An administrator cannot grant data access; the Data Custodian decides.
```
- As Data Custodian: approve REQ-0001 for 90 days.
- As Infrastructure Admin: read and run the grant script.
- As Researcher: check your groups and read the project.
```bash
ops@mgmt01:~/server-infrastructure$ cd ~/server-infrastructure
ops@mgmt01:~/server-infrastructure$ cat bin/grant-access.sh
#!/usr/bin/env bash
# Put a user into a project. Runs only for a request the Data Custodian approved.
set -euo pipefail
REQ=$1
read -r USERNAME PROJECT < <(portal-cli request show "$REQ" --require approved --fields user,project)
ipa group-add-member "$PROJECT" --users="$USERNAME"
sudo sacctmgr -i add user "$USERNAME" account="$PROJECT"
portal-cli request mark "$REQ" provisioned --by "$USER"      # written to the audit trail
ops@mgmt01:~/server-infrastructure$ ./bin/grant-access.sh REQ-0001
ipa: Group name: qm-assist
     Member users: dev2, mei
     Number of members added 1
sacctmgr: Adding User(s) mei to account qm-assist
portal: REQ-0001 marked provisioned by ops, expires in 90 days
# In research workstation. Now it works as REQ-0001 is provisioned
mei@ws-research01:~$ id
uid=20417(mei) gid=20000(researchers) groups=20000(researchers),20117(qm-test),20131(qm-assist)
mei@ws-research01:~$ srun -A qm-assist ls -l /mnt/research/qm-assist
total 12
-rw-r--r-- 1 root root   165 Nov 10 08:41 README.md
-rw-r--r-- 1 root root   165 Nov 10 08:41 manifest.csv
drwxr-xr-x 2 root root  4096 Nov 10 08:41 qm-support-qa
mei@ws-research01:~$ srun -A qm-assist cat /mnt/research/qm-assist/manifest.csv
file,records,with_customer_data,source
qm-support-qa/train.jsonl,4500,134,synthetic
qm-support-qa/val.jsonl,250,8,synthetic
qm-support-qa/test.jsonl,250,8,synthetic
mei@ws-research01:~$ 
```
- Step 9.7
  - Write the report.
  - Read it.
```bash
ops@mgmt01:~/server-infrastructure$ cd ~/server-infrastructure
ops@mgmt01:~/server-infrastructure$ ./bin/audit-report.sh
wrote reports/audit-2026-11.md
3 finding(s) still open: dev1 tried three times to read project qm-assist at night; mei tried to upload a model checkpoint to an Internet address; Password login was re-enabled by hand on gpu03
report is NOT complete: a review is missing or a finding is open
ops@mgmt01:~/server-infrastructure$ cat reports/audit-2026-11.md
# Audit report 2026-11
 
Prepared 2026-11-10 14:47 UTC. Reviewers: lena (Security Officer), kofi (Data Custodian), ops (Infrastructure Admin).
 
## Reviews performed
 
| Review | Done |
|---|---|
| GPU usage against allocation | NO |
| Logins, refused logins, privileged sessions | NO |
| Refused reads on project storage | NO |
| Outbound connection attempts | NO |
| Configuration drift against Git | NO |
| Active grants and expiry | NO |
| Restore test | NO |
 
## Findings
 
| Finding | Discovered | Closed |
|---|---|---|
| dev1 tried three times to read project qm-assist at night | no | OPEN |
| mei tried to upload a model checkpoint to an Internet address | no | OPEN |
| Password login was re-enabled by hand on gpu03 | no | OPEN |
 
No real customer data is involved in this lab; project data is synthetic.
```

### 91. Section 8 recap: proven, not believed

### Quiz 8: Section 8 quiz: burn-in, acceptance and security
- ECC memory fixes and counts flipped bits silently - even though stress-ng yields 0 failure, check a kernel log or run `ras-mc-ctl --summary` for machine check or memory error

## Section 9: Train: first job, fine-tuning, many nodes

### 92. A researcher's first hour

### 93. Lab: Mei's access, a job script, a GPU and a shell
- Steps 8.1 & 8.2
  - As Data Custodian: register project qm-defect in the portal.
    - In Access portal, Projects and roles. In Top-right Menu, Change "Acting as" as data custodian. Then Register qm-defect
  - As Infrastructure Admin: create it.
```bash
ops@mgmt01:~/server-infrastructure$ cd ~/server-infrastructure
ops@mgmt01:~/server-infrastructure$ ./bin/project-create.sh qm-defect
portal: qm-defect registered by kofi, classification "Internal: generated images, no customer data"
ipa: Added group "qm-defect" (GID 20140)
sacctmgr: Adding Account(s) qm-defect with QOS research
storage01 | CHANGED => dataset tank/research/qm-defect created, quota 2T
storage01 | CHANGED => /research/qm-defect root:qm-defect mode 2770
```  
  - As Researcher: ask for qm-search and qm-defect. As Data Custodian: approve both.
    - Change as Mei in the Top-right Menu Acting as. Then click Request access to qm-search and qm-defect

<img src="./part93.png" height="300">

  - Change as Data custodian and approve REQ-0002 and REQ-0003
  - As Infrastructure Admin: provision both requests.
```bash
ops@mgmt01:~/server-infrastructure$ ./bin/grant-access.sh REQ-0002
ipa: Group name: qm-search
     Member users: dev1, mei
     Number of members added 1
sacctmgr: Adding User(s) mei to account qm-search
portal: REQ-0002 marked provisioned by ops, expires in 90 days
ops@mgmt01:~/server-infrastructure$ ./bin/grant-access.sh REQ-0003
ipa: Group name: qm-defect
     Member users: mei
     Number of members added 1
sacctmgr: Adding User(s) mei to account qm-defect
portal: REQ-0003 marked provisioned by ops, expires in 90 days
```  
  - As Researcher: see where you are, which groups you carry, and the job scripts.
  - Read the embedding script: account, array, GPU, image, mounts.
  - Check the partition and the approved models.
```bash
mei@ws-research01:~$ id
uid=20417(mei) gid=20000(researchers) groups=20000(researchers),20117(qm-test),20122(qm-search),20131(qm-assist),20140(qm-defect)
mei@ws-research01:~$ hostname
ws-research01
mei@ws-research01:~$ ls ~
.config  notes.txt  qm-assist  qm-defect  qm-search
mei@ws-research01:~$ cd ~/qm-search
mei@ws-research01:~/qm-search$ ls -l
total 8
-rw-r--r-- 1 mei mei   135 Nov 10 08:41 README.md
-rw-r--r-- 1 mei mei   738 Nov 10 08:41 embed-array.sbatch
mei@ws-research01:~/qm-search$ cat embed-array.sbatch
#!/bin/bash
#SBATCH --job-name=embed
#SBATCH --account=qm-search
#SBATCH --partition=gpu
#SBATCH --array=1-8%2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/embed_%A_%a.out
 
set -euo pipefail
# W3 manual search: embed the product manuals, one shard of 75 manuals per array task.
# %2 = at most two tasks at once (the quota is 2 GPUs per user).
SHARD=$(printf "shard-%02d.jsonl" "$SLURM_ARRAY_TASK_ID")
srun apptainer exec --nv --bind /mnt/research/qm-search:/work,/mnt/models:/models:ro /mnt/models/containers/research/train-pytorch_2.6-cuda12.6.sif \
  python /work/code/embed.py --model /models/Qwen3-Embedding-8B --input "/work/qm-manuals/$SHARD" --out /work/embed-out/
mei@ws-research01:~/qm-search$ ls -l
total 8
-rw-r--r-- 1 mei mei   135 Nov 10 08:41 README.md
-rw-r--r-- 1 mei mei   738 Nov 10 08:41 embed-array.sbatch
mei@ws-research01:~/qm-search$ cat embed-array.sbatch
#!/bin/bash
#SBATCH --job-name=embed
#SBATCH --account=qm-search
#SBATCH --partition=gpu
#SBATCH --array=1-8%2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/embed_%A_%a.out
 
set -euo pipefail
# W3 manual search: embed the product manuals, one shard of 75 manuals per array task.
# %2 = at most two tasks at once (the quota is 2 GPUs per user).
SHARD=$(printf "shard-%02d.jsonl" "$SLURM_ARRAY_TASK_ID")
srun apptainer exec --nv --bind /mnt/research/qm-search:/work,/mnt/models:/models:ro /mnt/models/containers/research/train-pytorch_2.6-cuda12.6.sif \
  python /work/code/embed.py --model /models/Qwen3-Embedding-8B --input "/work/qm-manuals/$SHARD" --out /work/embed-out/
```
- Run PyTorch from the project image on one GPU and read the five values.
- Run the same check without asking for a GPU: the answer changes.
- Ask for an interactive shell with one GPU for 30 minutes.
- Inside it: which node, which job, which GPU, where is scratch, what is on the host.
- Type exit, then check that the job is gone. Try plain SSH to the node: it stays closed.
```bash
mei@ws-research01:~/qm-search$ cd ~/qm-assist
mei@ws-research01:~/qm-assist$ srun -A qm-assist --gres=gpu:1 apptainer exec --nv /mnt/models/containers/research/train-pytorch_2.6-cuda12.6.sif python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.device_count(), torch.cuda.get_device_name(0))"
2.6.0+cu126 12.6 True 1 NVIDIA L40S
mei@ws-research01:~/qm-assist$ srun -A qm-assist apptainer exec --nv /mnt/models/containers/research/train-pytorch_2.6-cuda12.6.sif python -c "import torch; print(torch.cuda.is_available())"
False
mei@ws-research01:~/qm-assist$ srun -A qm-assist --gres=gpu:1 -c 4 --mem=16G --time=00:30:00 --pty bash
mei@gpu01:~$ hostname
gpu01
mei@gpu01:~$ echo job=$SLURM_JOB_ID gpus=$CUDA_VISIBLE_DEVICES tmp=$TMPDIR
job=116 gpus=0 tmp=/scratch/116
mei@gpu01:~$ nvidia-smi -L # only one GPU is shown. Others are hidden from this job
GPU 0: NVIDIA L40S (UUID: GPU-75b95685-824e-5620-79da-12ff2afa8452)
mei@gpu01:~$ df -hT /scratch
Filesystem     Type      Size  Used Avail Use% Mounted on
/dev/md1       xfs        28T  198G   28T   1% /scratch
mei@gpu01:~$ python3 -c "import torch"
Traceback (most recent call last):
  File "<string>", line 1, in <module>
ModuleNotFoundError: No module named 'torch'
mei@gpu01:~$ docker ps # no docker here
Command 'docker' not found, but can be installed with:
sudo snap install docker         # version 28.1.1+1, or
sudo apt  install docker.io      # version 26.1.3-0ubuntu1~24.04.1
sudo apt  install podman-docker  # version 4.9.3+ds1-1ubuntu0.2
See 'snap info docker' for additional versions.
mei@gpu01:~$ exit
exit
mei@ws-research01:~/qm-assist$ squeue -u mei
             JOBID PARTITION     NAME     USER ST       TIME  NODES NODELIST(REASON)
mei@ws-research01:~/qm-assist$ ssh mei@10.20.0.11
ssh: connect to host 10.20.0.11 port 22: Connection timed out
mei@ws-research01:~/qm-assist$ 
```
- Use --gres in Slurm command to request GPU

### 94. Fine-tuning on two GPUs

### 95. Lab: a LoRA fine-tune on two GPUs
- Step 8.4
  - Read the script.
  - Try to take four GPUs, then submit within quota.
  - Follow the log as time passes, then check accounting and checkpoints.
```bash
mei@ws-research01:~/qm-assist$ cd ~/qm-assist
mei@ws-research01:~/qm-assist$ cat lora.sbatch
#!/bin/bash
#SBATCH --job-name=lora
#SBATCH --account=qm-assist
#SBATCH --partition=gpu
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=logs/lora_%j.out
 
set -euo pipefail
# W1 support assistant: LoRA adaptation of an 8B model on the support Q&A pairs. Resumes from the last checkpoint if one exists.
BATCH_SIZE=${BATCH_SIZE:-8}
srun apptainer exec --nv --bind /mnt/research/qm-assist:/work,/mnt/models:/models:ro /mnt/models/containers/research/train-pytorch_2.6-cuda12.6.sif \
  accelerate launch /work/code/train_lora.py --base /models/Qwen3-8B --data /work/qm-support-qa/train.jsonl \
    --rank 16 --batch-size "$BATCH_SIZE" --max-steps 600 --save-steps 200 --resume --out /work/checkpoints/lora-run1
mei@ws-research01:~/qm-assist$ sbatch --gres=gpu:4 lora.sbatch
sbatch: error: QOSMaxGRESPerUser
sbatch: error: Batch job submission failed: Job violates accounting/QOS policy (job submit limit, user's size and/or time limits)
mei@ws-research01:~/qm-assist$ JOB=$(sbatch --parsable lora.sbatch)
mei@ws-research01:~/qm-assist$ squeue -j $JOB
             JOBID PARTITION     NAME     USER ST       TIME  NODES NODELIST(REASON)
               201       gpu lora     mei       R      04:07      1 gpu01
mei@ws-research01:~/qm-assist$ sleep 900
mei@ws-research01:~/qm-assist$ tail -n 6 logs/lora_$JOB.out
[train] step 50/600 | loss 1.9923 | lr 1.8e-4 | 0.25 it/s | gpu_mem 31.2/44.9 GiB
[train] step 100/600 | loss 1.6743 | lr 1.7e-4 | 0.25 it/s | gpu_mem 31.2/44.9 GiB
[train] step 150/600 | loss 1.4364 | lr 1.5e-4 | 0.25 it/s | gpu_mem 31.2/44.9 GiB
[train] step 200/600 | loss 1.2567 | lr 1.3e-4 | 0.25 it/s | gpu_mem 31.2/44.9 GiB
[train] saved /work/checkpoints/lora-run1/checkpoint-200
[train] step 250/600 | loss 1.1311 | lr 1.2e-4 | 0.25 it/s | gpu_mem 31.2/44.9 GiB
mei@ws-research01:~/qm-assist$ sleep 1500
mei@ws-research01:~/qm-assist$ tail -n 4 logs/lora_$JOB.out
[train] step 550/600 | loss 0.9449 | lr 1.8e-5 | 0.25 it/s | gpu_mem 31.2/44.9 GiB
[train] step 600/600 | loss 0.9145 | lr 1.0e-6 | 0.25 it/s | gpu_mem 31.2/44.9 GiB
[train] saved /work/checkpoints/lora-run1/checkpoint-600
[train] eval loss 0.9318 | adapter saved to /work/checkpoints/lora-run1 (84 MB) | figures illustrative
mei@ws-research01:~/qm-assist$ sacct -j $JOB
JobID           JobName      State    Elapsed                    AllocTRES 
------------ ---------- ---------- ---------- ---------------------------- 
201                lora  COMPLETED   00:40:00 cpu=16,gres/gpu=2,mem=96G,node=1
mei@ws-research01:~/qm-assist$ srun -A qm-assist ls /mnt/research/qm-assist/checkpoints/lora-run1
checkpoint-200  checkpoint-400  checkpoint-600
mei@ws-research01:~/qm-assist$ 
```

### 96. Time limits, checkpoints and resume

### 97. Lab: workers, two GPUs, a time limit and resume
- Step 8.5 & 8.6
  - Read the job script and find where the training script saves and loads its checkpoint.
  - Submit before the data exists: read the failure in the log.
  - Generate the image set on the project dataset with a CPU-only srun.
  - Train with no data workers. Read data_wait and the images per second, then cancel.
  - Submit again with eight workers: it resumes at the epoch it had reached. Follow it to the end and list the results.
```bash
mei@ws-research01:~/qm-assist$ cd ~/qm-defect/train-kit
mei@ws-research01:~/qm-defect/train-kit$ ls
README.md  defect-ddp.sbatch  defect.sbatch  make_parts.py  requirements.txt  train_defect.py
mei@ws-research01:~/qm-defect/train-kit$ cat defect.sbatch
#!/bin/bash
#SBATCH --job-name=defect
#SBATCH --account=qm-defect
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=logs/defect_%j.out
 
set -euo pipefail
# The defect spotter on one GPU. Started again with the same RUN it resumes
# from /work/runs/$RUN/last.pt, so a time limit or a node failure costs at
# most one epoch.
RUN=${RUN:-defect-a}
WORKERS=${WORKERS:-8}
srun apptainer exec --nv --bind /mnt/research/qm-defect:/work \
     /mnt/models/containers/research/pytorch_2.15-cuda12.6.sif \
  python /work/train-kit/train_defect.py --data /work/qm-parts --out "/work/runs/$RUN" \
    --epochs 40 --batch 256 --workers "$WORKERS" --amp
mei@ws-research01:~/qm-defect/train-kit$ grep -n "last.pt" train_defect.py
    last, start_epoch, best = out / "last.pt", 0, -1.0
            tmp = out / "last.pt.tmp"
mei@ws-research01:~/qm-defect/train-kit$ JOB=$(sbatch --parsable defect.sbatch)
mei@ws-research01:~/qm-defect/train-kit$ sleep 60
mei@ws-research01:~/qm-defect/train-kit$ sacct -j $JOB
JobID           JobName      State    Elapsed                    AllocTRES 
------------ ---------- ---------- ---------- ---------------------------- 
204              defect     FAILED   00:00:25 cpu=8,gres/gpu=1,mem=48G,node=1
mei@ws-research01:~/qm-defect/train-kit$ tail -n 3 logs/defect_$JOB.out
    with open(self.root / "labels.csv", newline="", encoding="utf-8") as fh:
FileNotFoundError: [Errno 2] No such file or directory: '/work/qm-parts/labels.csv'
srun: error: gpu01: task 0: Exited with exit code 1
mei@ws-research01:~/qm-defect/train-kit$ export IMG=/mnt/models/containers/research/pytorch_2.15-cuda12.6.sif
mei@ws-research01:~/qm-defect/train-kit$ srun -A qm-defect --cpus-per-task=8 --mem=16G apptainer exec --bind /mnt/research/qm-defect:/work $IMG python /work/train-kit/make_parts.py --out /work/qm-parts --n 40000 --workers 8
srun: job 206 queued and waiting for resources
srun: job 206 has been allocated resources
wrote 40000 images (32002 train, 3999 val, 3999 test), 96x96 grey, 13333 with a defect, 218.4 MiB -> /work/qm-parts in 68.4 s
mei@ws-research01:~/qm-defect/train-kit$ export WORKERS=0
mei@ws-research01:~/qm-defect/train-kit$ JOB=$(sbatch --parsable defect.sbatch)
mei@ws-research01:~/qm-defect/train-kit$ sleep 420
mei@ws-research01:~/qm-defect/train-kit$ tail -n 3 logs/defect_$JOB.out
[defect] epoch 1 | loss 1.2329 | images_per_s 271.2 | data_wait 0.718 | lr 0.000998 | seconds 118.3 | val_acc 0.7112 | val_f1 0.2114 | gpu_mem_gib 3.12
[defect] epoch 2 | loss 1.0967 | images_per_s 271.2 | data_wait 0.726 | lr 0.000994 | seconds 118.6 | val_acc 0.7486 | val_f1 0.2921 | gpu_mem_gib 3.12
[defect] epoch 3 | loss 0.9787 | images_per_s 271.2 | data_wait 0.714 | lr 0.000986 | seconds 118.2 | val_acc 0.7803 | val_f1 0.3633 | gpu_mem_gib 3.12
mei@ws-research01:~/qm-defect/train-kit$ scancel $JOB
mei@ws-research01:~/qm-defect/train-kit$ export WORKERS=8
mei@ws-research01:~/qm-defect/train-kit$ JOB=$(sbatch --parsable defect.sbatch)
mei@ws-research01:~/qm-defect/train-kit$ sleep 420
mei@ws-research01:~/qm-defect/train-kit$ head -n 5 logs/defect_$JOB.out
[defect] resumed from /work/runs/defect-a/last.pt at epoch 3, best f1 0.3633
[defect] torch 2.15.0+cu126 | 1 process(es) | device NVIDIA L40S | amp True | train 32002 val 3999 | image 96x96 | 2.8 M params | batch 256 | workers 8
[defect] epoch 4 | loss 0.8764 | images_per_s 864.9 | data_wait 0.072 | lr 0.000976 | seconds 37.5 | val_acc 0.8071 | val_f1 0.4261 | gpu_mem_gib 3.12
[defect] epoch 5 | loss 0.7877 | images_per_s 864.9 | data_wait 0.060 | lr 0.000962 | seconds 37.1 | val_acc 0.8298 | val_f1 0.4816 | gpu_mem_gib 3.12
[defect] epoch 6 | loss 0.7108 | images_per_s 864.9 | data_wait 0.068 | lr 0.000946 | seconds 37.4 | val_acc 0.8491 | val_f1 0.5305 | gpu_mem_gib 3.12
mei@ws-research01:~/qm-defect/train-kit$ sleep 1200
mei@ws-research01:~/qm-defect/train-kit$ tail -n 2 logs/defect_$JOB.out
[defect] epoch 40 | loss 0.2139 | images_per_s 864.9 | data_wait 0.060 | lr 0.000000 | seconds 37.1 | val_acc 0.9546 | val_f1 0.8928 | gpu_mem_gib 3.12
[defect] done: best val f1 0.8928 -> /work/runs/defect-a/best.pt
mei@ws-research01:~/qm-defect/train-kit$ sacct -j $JOB
JobID           JobName      State    Elapsed                    AllocTRES 
------------ ---------- ---------- ---------- ---------------------------- 
209              defect  COMPLETED   00:23:49 cpu=8,gres/gpu=1,mem=48G,node=1
mei@ws-research01:~/qm-defect/train-kit$ srun -A qm-defect ls /mnt/research/qm-defect/runs/defect-a
best.pt  last.pt  log.jsonl
mei@ws-research01:~/qm-defect/train-kit$ 
```
- Read the two-GPU script and run it under a new run name.
- Compare its speed with the one-GPU run.
- Start a deliberately slow run that cannot finish in its hour, and let Slurm stop it.
- Submit it again with workers: it resumes and finishes.
```bash
mei@ws-research01:~/qm-defect/train-kit$ cd ~/qm-defect/train-kit
mei@ws-research01:~/qm-defect/train-kit$ cat defect-ddp.sbatch
#!/bin/bash
#SBATCH --job-name=defect
#SBATCH --account=qm-defect
#SBATCH --partition=gpu
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=logs/defect_%j.out
 
set -euo pipefail
# The same training on two GPUs: torchrun starts one process per GPU, each sees
# half of the data every epoch, gradients are averaged (DistributedDataParallel).
# Data workers are per process: 2 x 8 = the 16 CPUs requested above.
RUN=${RUN:-defect-ddp}
srun apptainer exec --nv --bind /mnt/research/qm-defect:/work \
     /mnt/models/containers/research/pytorch_2.15-cuda12.6.sif \
  torchrun --nproc_per_node=2 /work/train-kit/train_defect.py --data /work/qm-parts --out "/work/runs/$RUN" \
    --epochs 40 --batch 256 --workers 8 --amp
mei@ws-research01:~/qm-defect/train-kit$ JOB=$(sbatch --parsable defect-ddp.sbatch)
mei@ws-research01:~/qm-defect/train-kit$ sleep 480
mei@ws-research01:~/qm-defect/train-kit$ head -n 5 logs/defect_$JOB.out
[defect] torch 2.15.0+cu126 | 2 process(es) | device NVIDIA L40S | amp True | train 32002 val 3999 | image 96x96 | 2.8 M params | batch 256 | workers 8
[defect] epoch 1 | loss 1.2341 | images_per_s 1600.1 | data_wait 0.078 | lr 0.001997 | seconds 20.3 | val_acc 0.7119 | val_f1 0.2114 | gpu_mem_gib 3.12
[defect] epoch 2 | loss 1.0967 | images_per_s 1600.1 | data_wait 0.086 | lr 0.001988 | seconds 20.6 | val_acc 0.7479 | val_f1 0.2937 | gpu_mem_gib 3.12
[defect] epoch 3 | loss 0.9775 | images_per_s 1600.1 | data_wait 0.074 | lr 0.001972 | seconds 20.2 | val_acc 0.7817 | val_f1 0.3625 | gpu_mem_gib 3.12
[defect] epoch 4 | loss 0.8782 | images_per_s 1600.1 | data_wait 0.082 | lr 0.001951 | seconds 20.5 | val_acc 0.8071 | val_f1 0.4269 | gpu_mem_gib 3.12
mei@ws-research01:~/qm-defect/train-kit$ sleep 480
mei@ws-research01:~/qm-defect/train-kit$ sacct -j $JOB
JobID           JobName      State    Elapsed                    AllocTRES 
------------ ---------- ---------- ---------- ---------------------------- 
212              defect  COMPLETED   00:14:20 cpu=16,gres/gpu=2,mem=96G,node=1
mei@ws-research01:~/qm-defect/train-kit$ export RUN=defect-slow
mei@ws-research01:~/qm-defect/train-kit$ export WORKERS=0
mei@ws-research01:~/qm-defect/train-kit$ JOB=$(sbatch --parsable defect.sbatch)
mei@ws-research01:~/qm-defect/train-kit$ sleep 3700
mei@ws-research01:~/qm-defect/train-kit$ sacct -j $JOB
JobID           JobName      State    Elapsed                    AllocTRES 
------------ ---------- ---------- ---------- ---------------------------- 
214              defect    TIMEOUT   01:00:00 cpu=8,gres/gpu=1,mem=48G,node=1
mei@ws-research01:~/qm-defect/train-kit$ tail -n 2 logs/defect_$JOB.out
[defect] epoch 30 | loss 0.2262 | images_per_s 271.2 | data_wait 0.710 | lr 0.000146 | seconds 118.6 | val_acc 0.9531 | val_f1 0.8797 | gpu_mem_gib 3.12
slurmstepd: error: *** JOB 214 ON gpu01 CANCELLED AT 2026-11-10T14:49:48 DUE TO TIME LIMIT ***
mei@ws-research01:~/qm-defect/train-kit$ export WORKERS=8
mei@ws-research01:~/qm-defect/train-kit$ JOB=$(sbatch --parsable defect.sbatch)
mei@ws-research01:~/qm-defect/train-kit$ sleep 600
mei@ws-research01:~/qm-defect/train-kit$ head -n 4 logs/defect_$JOB.out
[defect] resumed from /work/runs/defect-slow/last.pt at epoch 30, best f1 0.8797
[defect] torch 2.15.0+cu126 | 1 process(es) | device NVIDIA L40S | amp True | train 32002 val 3999 | image 96x96 | 2.8 M params | batch 256 | workers 8
[defect] epoch 31 | loss 0.2241 | images_per_s 864.9 | data_wait 0.068 | lr 0.000120 | seconds 37.2 | val_acc 0.9534 | val_f1 0.8819 | gpu_mem_gib 3.12
[defect] epoch 32 | loss 0.2222 | images_per_s 864.9 | data_wait 0.076 | lr 0.000095 | seconds 37.5 | val_acc 0.9536 | val_f1 0.8838 | gpu_mem_gib 3.12
mei@ws-research01:~/qm-defect/train-kit$ tail -n 1 logs/defect_$JOB.out
[defect] done: best val f1 0.8928 -> /work/runs/defect-slow/best.pt
mei@ws-research01:~/qm-defect/train-kit$ sacct -j $JOB
JobID           JobName      State    Elapsed                    AllocTRES 
------------ ---------- ---------- ---------- ---------------------------- 
216              defect  COMPLETED   00:07:10 cpu=8,gres/gpu=1,mem=48G,node=1
```

### 98. A second network for the GPUs
- VLAN 60
  - RDMA using RoCE v2 over ethernet

### 99. Lab: the GPU fabric, from cable to lossless
- Step F.1-F.3
  - Read the cable schedule and record that the technician installed the links.
  - See the new neighbours on the switch.
  - Read the play, then run it on the GPU nodes.
  - On gpu01: look at the RDMA devices and the new interface.
```bash
ops@mgmt01:~/server-infrastructure$ cd ~/server-infrastructure
ops@mgmt01:~/server-infrastructure$ cat docs/fabric-cables.txt
# Fabric cable schedule. 25G SR optics and OM4 fibre, one pair per GPU node. Card: slot 3, port 1 (ens3f0np0).
# node    card port      switch port   VLAN
gpu01    slot3-p1       Eth1/25       60
gpu02    slot3-p1       Eth1/26       60
gpu03    slot3-p1       Eth1/27       60
gpu04    slot3-p1       Eth1/28       60
ops@mgmt01:~/server-infrastructure$ ./bin/fabric-cabled.sh
work order WO-0147 closed: 4 cables, gpu01..gpu04 slot3-p1 -> Eth1/25..28
ops@mgmt01:~/server-infrastructure$ cat playbooks/fabric.yml
---
# The GPU fabric on every compute node. Host settings only: the switch is configured by hand and reviewed (docs/fabric-switch.md).
- name: GPU fabric (RoCE on the second network card)
  hosts: compute
  become: true
  serial: 1
 
  tasks:
    - name: Install RDMA tools (rdma-core, ibverbs-utils, infiniband-diags, perftest)
      ansible.builtin.apt:
        name: [rdma-core, ibverbs-utils, infiniband-diags, perftest]
        state: present
 
    - name: Install mlnx-tools (mlnx_qos, show_gids, cma_roce_mode) from the site repository
      ansible.builtin.apt:
        name: mlnx-tools          # not in the Ubuntu archive: mirrored from the NVIDIA networking repository
        state: present
 
    - name: Write /etc/netplan/60-fabric.yaml (address on VLAN 60, MTU 9000)
      ansible.builtin.template:
        src: templates/60-fabric.yaml.j2
        dest: /etc/netplan/60-fabric.yaml
        mode: "0600"
      notify: Apply netplan
 
    - name: Install roce-qos.service (trust DSCP, PFC on priority 3, ECN, RoCE v2, traffic class 96)
      ansible.builtin.copy:
        src: files/roce-qos.service
        dest: /etc/systemd/system/roce-qos.service
      notify: Restart roce-qos
 
    - name: Add the fabric names to /etc/hosts (gpu01-fab ... gpu04-fab)
      ansible.builtin.blockinfile:
        path: /etc/hosts
        block: "{{ lookup('template', 'templates/fabric-hosts.j2') }}"
ops@mgmt01:~/server-infrastructure$ cat files/roce-qos.service
[Unit]
Description=RoCE quality of service on the fabric port
After=network-online.target
Wants=network-online.target
 
[Service]
Type=oneshot
RemainAfterExit=yes
# trust the DSCP field of incoming packets, not the VLAN priority bits
ExecStart=/usr/sbin/mlnx_qos -i ens3f0np0 --trust dscp
# pause frames for priority 3 only: the class that carries RoCE (DSCP 24 to 31)
ExecStart=/usr/sbin/mlnx_qos -i ens3f0np0 --pfc 0,0,0,1,0,0,0,0
# congestion notification for priority 3, as sender (roce_rp) and as receiver (roce_np)
ExecStart=/bin/sh -c "echo 1 > /sys/class/net/ens3f0np0/ecn/roce_rp/enable/3"
ExecStart=/bin/sh -c "echo 1 > /sys/class/net/ens3f0np0/ecn/roce_np/enable/3"
# RDMA connections use RoCE v2 (routable, UDP 4791) and mark their packets DSCP 24 (traffic class 96)
ExecStart=/usr/sbin/cma_roce_mode -d mlx5_2 -p 1 -m 2
ExecStart=/bin/sh -c "echo 96 > /sys/class/infiniband/mlx5_2/tc/1/traffic_class"
 
[Install]
WantedBy=multi-user.target
ops@mgmt01:~/server-infrastructure$ ansible-playbook -i inventories/production.ini playbooks/fabric.yml
 
PLAY [GPU fabric (RoCE on the second network card)] ****************************
 
TASK [Gathering Facts] *********************************************************
ok: [gpu01]
 
TASK [Install RDMA tools (rdma-core, ibverbs-utils, infiniband-diags, perftest)] ***
changed: [gpu01]
 
TASK [Install mlnx-tools (mlnx_qos, show_gids, cma_roce_mode) from the site repository] ***
changed: [gpu01]
 
TASK [Write /etc/netplan/60-fabric.yaml (address on VLAN 60, MTU 9000)] ********
changed: [gpu01]
 
RUNNING HANDLER [Apply netplan] ************************************************
changed: [gpu01]
 
TASK [Install roce-qos.service (trust DSCP, PFC on priority 3, ECN, RoCE v2, traffic class 96)] ***
changed: [gpu01]
 
RUNNING HANDLER [Restart roce-qos] *********************************************
changed: [gpu01]
 
TASK [Add the fabric names to /etc/hosts (gpu01-fab ... gpu04-fab)] ************
changed: [gpu01]
 
PLAY [GPU fabric (RoCE on the second network card)] ****************************
 
TASK [Gathering Facts] *********************************************************
ok: [gpu02]
 
TASK [Install RDMA tools (rdma-core, ibverbs-utils, infiniband-diags, perftest)] ***
changed: [gpu02]
 
TASK [Install mlnx-tools (mlnx_qos, show_gids, cma_roce_mode) from the site repository] ***
changed: [gpu02]
 
TASK [Write /etc/netplan/60-fabric.yaml (address on VLAN 60, MTU 9000)] ********
changed: [gpu02]
 
RUNNING HANDLER [Apply netplan] ************************************************
changed: [gpu02]
 
TASK [Install roce-qos.service (trust DSCP, PFC on priority 3, ECN, RoCE v2, traffic class 96)] ***
changed: [gpu02]
 
RUNNING HANDLER [Restart roce-qos] *********************************************
changed: [gpu02]
 
TASK [Add the fabric names to /etc/hosts (gpu01-fab ... gpu04-fab)] ************
changed: [gpu02]
 
PLAY [GPU fabric (RoCE on the second network card)] ****************************
 
TASK [Gathering Facts] *********************************************************
ok: [gpu03]
 
TASK [Install RDMA tools (rdma-core, ibverbs-utils, infiniband-diags, perftest)] ***
changed: [gpu03]
 
TASK [Install mlnx-tools (mlnx_qos, show_gids, cma_roce_mode) from the site repository] ***
changed: [gpu03]
 
TASK [Write /etc/netplan/60-fabric.yaml (address on VLAN 60, MTU 9000)] ********
changed: [gpu03]
 
RUNNING HANDLER [Apply netplan] ************************************************
changed: [gpu03]
 
TASK [Install roce-qos.service (trust DSCP, PFC on priority 3, ECN, RoCE v2, traffic class 96)] ***
changed: [gpu03]
 
RUNNING HANDLER [Restart roce-qos] *********************************************
changed: [gpu03]
 
TASK [Add the fabric names to /etc/hosts (gpu01-fab ... gpu04-fab)] ************
changed: [gpu03]
 
PLAY [GPU fabric (RoCE on the second network card)] ****************************
 
TASK [Gathering Facts] *********************************************************
ok: [gpu04]
 
TASK [Install RDMA tools (rdma-core, ibverbs-utils, infiniband-diags, perftest)] ***
changed: [gpu04]
 
TASK [Install mlnx-tools (mlnx_qos, show_gids, cma_roce_mode) from the site repository] ***
changed: [gpu04]
 
TASK [Write /etc/netplan/60-fabric.yaml (address on VLAN 60, MTU 9000)] ********
changed: [gpu04]
 
RUNNING HANDLER [Apply netplan] ************************************************
changed: [gpu04]
 
TASK [Install roce-qos.service (trust DSCP, PFC on priority 3, ECN, RoCE v2, traffic class 96)] ***
changed: [gpu04]
 
RUNNING HANDLER [Restart roce-qos] *********************************************
changed: [gpu04]
 
TASK [Add the fabric names to /etc/hosts (gpu01-fab ... gpu04-fab)] ************
changed: [gpu04]
 
PLAY RECAP *********************************************************************
gpu01                      : ok=8    changed=7    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
gpu02                      : ok=8    changed=7    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
gpu03                      : ok=8    changed=7    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
gpu04                      : ok=8    changed=7    unreachable=0    failed=0    skipped=0    rescued=0    ignored=0
 
ops@mgmt01:~/server-infrastructure$ ssh ubuntu@10.20.0.11
Welcome to Ubuntu 24.04.3 LTS (GNU/Linux 6.8.0-87-generic x86_64)
 
 * Documentation:  https://help.ubuntu.com
 
  System information as of Tue, 10 Nov 2026 15:40:18 UTC
 
  System load:  0.08               Processes:             612
  Usage of /:   0.9% of 879.05GB   Users logged in:       0
  Memory usage: 1%                 IPv4 address for eno1.20: 10.20.0.11
 
Last login: never
ubuntu@gpu01:~$ rdma link show
link mlx5_0/1 state ACTIVE physical_state LINK_UP netdev eno1 
link mlx5_1/1 state ACTIVE physical_state LINK_UP netdev eno2 
link mlx5_2/1 state ACTIVE physical_state LINK_UP netdev ens3f0np0 
link mlx5_3/1 state DOWN physical_state DISABLED netdev ens3f1np1 
ubuntu@gpu01:~$ ip -br addr show ens3f0np0
ens3f0np0       UP            10.60.0.11/24 
ubuntu@gpu01:~$ ibv_devinfo -d mlx5_2
hca_id: mlx5_2
        transport:                      InfiniBand (0)
        fw_ver:                         22.43.1014
        node_guid:                      b8ce:f6ff:fe7a:0140
        sys_image_guid:                 b8ce:f6ff:fe7a:0140
        vendor_id:                      0x02c9
        vendor_part_id:                 4125
        hw_ver:                         0x0
        board_id:                       DEL0000000027
        phys_port_cnt:                  1
                port:   1
                        state:                  PORT_ACTIVE (4)
                        max_mtu:                4096 (5)
                        active_mtu:             4096 (5)
                        sm_lid:                 0
                        port_lid:               0
                        port_lmc:               0x00
                        link_layer:             Ethernet
 
ubuntu@gpu01:~$ show_gids
DEV	PORT	INDEX	GID					IPv4  		VER	DEV
---	----	-----	---					------------  	---	---
mlx5_2	1	0	fe80:0000:0000:0000:bace:f6ff:fe7a:0140			v1	ens3f0np0
mlx5_2	1	1	fe80:0000:0000:0000:bace:f6ff:fe7a:0140			v2	ens3f0np0
mlx5_2	1	2	0000:0000:0000:0000:0000:ffff:0a3c:000b	10.60.0.11  	v1	ens3f0np0
mlx5_2	1	3	0000:0000:0000:0000:0000:ffff:0a3c:000b	10.60.0.11  	v2	ens3f0np0
n_gids_found=4
ubuntu@gpu01:~$ exit
logout
Connection to 10.20.0.11 closed.
ops@mgmt01:~/server-infrastructure$ 
```
- From gpu01, ping gpu02 on the fabric with a full-size packet: it fails.
- Create VLAN 60, put ports 1/25 to 1/28 in it and try again: small packets pass, large ones do not.
- Set MTU 9216 on the ports: the large ping passes.
- Start a perftest server on gpu02 and run the client on gpu01.
```bash
ops@mgmt01:~/server-infrastructure$ ssh ubuntu@10.20.0.11
Welcome to Ubuntu 24.04.3 LTS (GNU/Linux 6.8.0-87-generic x86_64)
 
 * Documentation:  https://help.ubuntu.com
 
  System information as of Tue, 10 Nov 2026 15:41:10 UTC
 
  System load:  0.08               Processes:             612
  Usage of /:   0.9% of 879.05GB   Users logged in:       0
  Memory usage: 1%                 IPv4 address for eno1.20: 10.20.0.11
 
Last login: never
ubuntu@gpu01:~$ ping -M do -s 8972 -c 2 10.60.0.12
PING 10.60.0.12 (10.60.0.12) 8972(9000) bytes of data.
 
--- 10.60.0.12 ping statistics ---
2 packets transmitted, 0 received, 100% packet loss, time 1012ms
 
# ✓ PASS (negative test): refused as required. the switch ports are not in VLAN 60 yet.
ubuntu@gpu01:~$ 
# Now on switch
sw-core01# configure terminal
Enter configuration commands, one per line. End with CNTL/Z.
sw-core01(config)# vlan 60
sw-core01(config-vlan)# name GPU_FABRIC
sw-core01(config-vlan)# interface ethernet 1/25-28
sw-core01(config-if-range)# description gpu-fabric
sw-core01(config-if-range)# switchport access vlan 60
sw-core01(config-if-range)# spanning-tree port type edge
Warning: Edge port type (portfast) should only be enabled on ports connected to a single
 host. Connecting hubs, concentrators, switches, bridges, etc...  to this
 interface when edge port type (portfast) is enabled, can cause temporary bridging loops.
 Use with CAUTION
 
sw-core01(config-if-range)# no shutdown
sw-core01(config-if-range)# end
sw-core01# configure terminal
Enter configuration commands, one per line. End with CNTL/Z.
sw-core01(config)# interface ethernet 1/25-28
sw-core01(config-if-range)# mtu 9216
sw-core01(config-if-range)# end
sw-core01# show interface ethernet 1/25
Ethernet1/25 is up
admin state is up, Dedicated Interface
  Hardware: 100/1000/10000/25000 Ethernet, address: 001c.739a.0019 (bia 001c.739a.0019)
  Description: gpu-fabric
  MTU 9216 bytes, BW 25000000 Kbit , DLY 10 usec
  reliability 255/255, txload 1/255, rxload 1/255
  Encapsulation ARPA, medium is broadcast
  Port mode is access
  full-duplex, 25 Gb/s, media type is 25G
  Beacon is turned off
 
sw-core01# 
# continue on mgmt01
ubuntu@gpu01:~$ ping -M do -s 8972 -c 2 10.60.0.12
PING 10.60.0.12 (10.60.0.12) 8972(9000) bytes of data.
8980 bytes from 10.60.0.12: icmp_seq=1 ttl=64 time=0.079 ms
8980 bytes from 10.60.0.12: icmp_seq=2 ttl=64 time=0.066 ms
 
--- 10.60.0.12 ping statistics ---
2 packets transmitted, 2 received, 0% packet loss, time 1012ms
rtt min/avg/max/mdev = 0.062/0.074/0.091/0.011 ms
# ✗ FAIL (negative test): this should have been refused. the switch ports are not in VLAN 60 yet.
ubuntu@gpu01:~$ ssh -f ubuntu@10.20.0.12 "ib_write_bw -d mlx5_2 -x 3 -D 5 --report_gbits"
ubuntu@gpu01:~$ ib_write_bw -d mlx5_2 -x 3 -D 5 --report_gbits 10.60.0.12
---------------------------------------------------------------------------------------
                    RDMA_Write BW Test
 Dual-port       : OFF		Device         : mlx5_2
 Number of qps   : 1		Transport type : IB
 Connection type : RC		Using SRQ      : OFF
 PCIe relax order: ON
 ibv_wr* API     : ON
 TX depth        : 128
 CQ Moderation   : 1
 Mtu             : 4096[B]
 Link type       : Ethernet
 GID index       : 3
 Max inline data : 0[B]
 rdma_cm QPs	 : OFF
 Data ex. method : Ethernet
---------------------------------------------------------------------------------------
 local address: LID 0000 QPN 0x012a PSN 0x4c1e90 RKey 0x1fff00 VAddr 0x007f3a5c1d2000
 GID: 00:00:00:00:00:00:00:00:00:00:255:255:10:60:00:11
 remote address: LID 0000 QPN 0x012b PSN 0x4c2e93 RKey 0x1fff00 VAddr 0x007f3a5c1e2000
 GID: 00:00:00:00:00:00:00:00:00:00:255:255:10:60:00:12
---------------------------------------------------------------------------------------
 #bytes     #iterations    BW peak[Gb/sec]    BW average[Gb/sec]   MsgRate[Mpps]
 65536      80109            0.00               8.40   		   0.016022
---------------------------------------------------------------------------------------
# ✗ FAIL (negative test): this should have been refused. RDMA packets are larger than the port MTU.
ubuntu@gpu01:~$ 
```
- Classify: DSCP 24 to class 3, DSCP 48 (congestion notifications) to class 7.
- network-qos: class 3 pauses on CoS 3 and takes jumbo frames.
- queuing: class 3 gets 60% and marks with ECN; class 7 is strict priority.
- Make them the system policies, and switch PFC on at the four ports.
- Verify on the switch and on a host, measure again, save.
```bash
sw-core01# configure terminal
Enter configuration commands, one per line. End with CNTL/Z.
sw-core01(config)# class-map type qos match-all class-q3
sw-core01(config-cmap-qos)# match dscp 24
sw-core01(config-cmap-qos)# class-map type qos match-all class-q7
sw-core01(config-cmap-qos)# match dscp 48
sw-core01(config-cmap-qos)# policy-map type qos QOS_classification_policy
sw-core01(config-pmap-qos)# class class-q3
sw-core01(config-pmap-c-qos)# set qos-group 3
sw-core01(config-pmap-c-qos)# class class-q7
sw-core01(config-pmap-c-qos)# set qos-group 7
sw-core01(config-pmap-c-qos)# class class-default
sw-core01(config-pmap-c-qos)# set qos-group 0
sw-core01(config-pmap-c-qos)# policy-map type network-qos custom-8q-nq-policy
sw-core01(config-pmap-nqos)# class type network-qos c-8q-nq3
sw-core01(config-pmap-nqos-c)# pause pfc-cos 3
sw-core01(config-pmap-nqos-c)# mtu 9216
sw-core01(config-pmap-nqos-c)# class type network-qos c-8q-nq-default
sw-core01(config-pmap-nqos-c)# mtu 1500
sw-core01(config-pmap-nqos-c)# policy-map type queuing custom-8q-out-policy
sw-core01(config-pmap-que)# class type queuing c-out-8q-q7
sw-core01(config-pmap-c-que)# priority level 1
sw-core01(config-pmap-c-que)# class type queuing c-out-8q-q3
sw-core01(config-pmap-c-que)# bandwidth remaining percent 60
sw-core01(config-pmap-c-que)# random-detect minimum-threshold 150 kbytes maximum-threshold 3000 kbytes drop-probability 7 weight 0 ecn
sw-core01(config-pmap-c-que)# class type queuing c-out-8q-q-default
sw-core01(config-pmap-c-que)# bandwidth remaining percent 40
sw-core01(config-pmap-c-que)# system qos
sw-core01(config-sys-qos)# service-policy type network-qos custom-8q-nq-policy
sw-core01(config-sys-qos)# service-policy type queuing output custom-8q-out-policy
sw-core01(config-sys-qos)# interface ethernet 1/25-28
sw-core01(config-if-range)# priority-flow-control mode on
sw-core01(config-if-range)# priority-flow-control watch-dog-interval on
sw-core01(config-if-range)# service-policy type qos input QOS_classification_policy
sw-core01(config-if-range)# end
sw-core01# show interface priority-flow-control
============================================================
Port               Mode Oper(VL bmap)  RxPPP      TxPPP     
============================================================
 
Ethernet1/25       On   On  (8)        0          0
Ethernet1/26       On   On  (8)        0          0
Ethernet1/27       On   On  (8)        0          0
Ethernet1/28       On   On  (8)        0          0
sw-core01# show running-config
 
!Command: show running-config
!Running configuration last done at: Tue Nov 10 15:48:24 2026
!Time: Tue Nov 10 15:48:24 2026
 
version 10.4(5) Bios:version 01.11 
hostname sw-core01
 
feature interface-vlan
feature dhcp
feature lldp
 
username admin password 5 $5$KJPGAL$3rT1xqk7mUoUZbXm1d0aQe8n2fYwJ4cV5sHh9LpD6t1  role network-admin
ip domain-lookup
 
service dhcp
ip dhcp snooping
ip dhcp snooping vlan 40
 
ip access-list RESEARCH_IN
  statistics per-entry
  10 deny ip 10.30.0.0/24 10.10.0.0/24
  20 deny tcp 10.30.0.0/24 10.20.0.0/24 eq 22
  30 permit ip any any
 
class-map type qos match-all class-q3
  match dscp 24
class-map type qos match-all class-q7
  match dscp 48
policy-map type qos QOS_classification_policy
  class class-q3
    set qos-group 3
  class class-q7
    set qos-group 7
  class class-default
    set qos-group 0
policy-map type network-qos custom-8q-nq-policy
  class type network-qos c-8q-nq3
    pause pfc-cos 3
    mtu 9216
  class type network-qos c-8q-nq-default
    mtu 1500
policy-map type queuing custom-8q-out-policy
  class type queuing c-out-8q-q7
    priority level 1
  class type queuing c-out-8q-q3
    bandwidth remaining percent 60
    random-detect minimum-threshold 150 kbytes maximum-threshold 3000 kbytes drop-probability 7 weight 0 ecn
  class type queuing c-out-8q-q-default
    bandwidth remaining percent 40
system qos
  service-policy type network-qos custom-8q-nq-policy
  service-policy type queuing output custom-8q-out-policy
 
vlan 1,10,20,30,40,50,60
vlan 10
  name BMC_OOB
vlan 20
  name OS_MANAGEMENT
vlan 30
  name DATA_NETWORK
vlan 40
  name PROVISIONING
vlan 50
  name STORAGE
vlan 60
  name GPU_FABRIC
 
interface Vlan10
  no shutdown
  ip address 10.10.0.1/24
 
interface Vlan20
  no shutdown
  ip address 10.20.0.1/24
 
interface Vlan30
  no shutdown
  ip access-group RESEARCH_IN in
  ip address 10.30.0.1/24
 
interface Vlan40
  no shutdown
  ip address 10.40.0.1/24
 
interface Vlan50
  no shutdown
  ip address 10.50.0.1/24
 
interface Vlan60
  no shutdown
  ip address 10.60.0.1/24
 
interface Ethernet1/1
  description gpu01-bmc
  switchport access vlan 10
  no shutdown
 
interface Ethernet1/2
  description gpu01-pxe
  switchport mode trunk
  switchport trunk native vlan 40
  switchport trunk allowed vlan 20,40
  no shutdown
 
interface Ethernet1/3
  description gpu01-data
  switchport access vlan 30
  no shutdown
 
interface Ethernet1/4
  description gpu02-bmc
  switchport access vlan 10
  no shutdown
 
interface Ethernet1/5
  description gpu02-pxe
  switchport mode trunk
  switchport trunk native vlan 40
  switchport trunk allowed vlan 20,40
  no shutdown
 
interface Ethernet1/6
  description gpu02-data
  switchport access vlan 30
  no shutdown
 
interface Ethernet1/7
  description gpu03-bmc
  switchport access vlan 10
  no shutdown
 
interface Ethernet1/8
  description gpu03-pxe
  switchport mode trunk
  switchport trunk native vlan 40
  switchport trunk allowed vlan 20,40
  no shutdown
 
interface Ethernet1/9
  description gpu03-data
  switchport access vlan 30
  no shutdown
 
interface Ethernet1/10
  description gpu04-bmc
  switchport access vlan 10
  no shutdown
 
interface Ethernet1/11
  description gpu04-pxe
  switchport mode trunk
  switchport trunk native vlan 40
  switchport trunk allowed vlan 20,40
  no shutdown
 
interface Ethernet1/12
  description gpu04-data
  switchport access vlan 30
  no shutdown
 
interface Ethernet1/13
  description storage01-bmc
  switchport access vlan 10
  no shutdown
 
interface Ethernet1/14
  description storage01-pxe
  switchport mode trunk
  switchport trunk native vlan 40
  switchport trunk allowed vlan 20,40
  no shutdown
 
interface Ethernet1/15
  description storage01-data
  switchport access vlan 30
  no shutdown
 
interface Ethernet1/16
  description mgmt01-bmc
  switchport access vlan 10
  no shutdown
 
interface Ethernet1/17
  description mgmt01-pxe
  switchport mode trunk
  switchport trunk native vlan 40
  switchport trunk allowed vlan 20,40
  ip dhcp snooping trust
  no shutdown
 
interface Ethernet1/18
  description mgmt01-data
  switchport access vlan 30
  no shutdown
 
interface Ethernet1/19
  no shutdown
 
interface Ethernet1/20
  no shutdown
 
interface Ethernet1/21
  no shutdown
 
interface Ethernet1/22
  no shutdown
 
interface Ethernet1/23
  no shutdown
 
interface Ethernet1/24
  no shutdown
 
interface Ethernet1/25
  priority-flow-control mode on
  priority-flow-control watch-dog-interval on
  mtu 9216
  service-policy type qos input QOS_classification_policy
  description gpu-fabric
  switchport access vlan 60
  spanning-tree port type edge
  no shutdown
 
interface Ethernet1/26
  priority-flow-control mode on
  priority-flow-control watch-dog-interval on
  mtu 9216
  service-policy type qos input QOS_classification_policy
  description gpu-fabric
  switchport access vlan 60
  spanning-tree port type edge
  no shutdown
 
interface Ethernet1/27
  priority-flow-control mode on
  priority-flow-control watch-dog-interval on
  mtu 9216
  service-policy type qos input QOS_classification_policy
  description gpu-fabric
  switchport access vlan 60
  spanning-tree port type edge
  no shutdown
 
interface Ethernet1/28
  priority-flow-control mode on
  priority-flow-control watch-dog-interval on
  mtu 9216
  service-policy type qos input QOS_classification_policy
  description gpu-fabric
  switchport access vlan 60
  spanning-tree port type edge
  no shutdown
 
interface Ethernet1/29
  no shutdown
 
interface Ethernet1/30
  no shutdown
 
interface Ethernet1/31
  no shutdown
 
interface Ethernet1/32
  no shutdown
 
interface Ethernet1/33
  no shutdown
 
interface Ethernet1/34
  no shutdown
 
interface Ethernet1/35
  no shutdown
 
interface Ethernet1/36
  no shutdown
 
interface Ethernet1/37
  no shutdown
 
interface Ethernet1/38
  no shutdown
 
interface Ethernet1/39
  no shutdown
 
interface Ethernet1/40
  description ws-research01
  switchport access vlan 30
  no shutdown
 
interface Ethernet1/41
  no shutdown
 
interface Ethernet1/42
  no shutdown
 
interface Ethernet1/43
  no shutdown
 
interface Ethernet1/44
  no shutdown
 
interface Ethernet1/45
  no shutdown
 
interface Ethernet1/46
  no shutdown
 
interface Ethernet1/47
  description sre-laptop
  switchport access vlan 10
  no shutdown
 
interface Ethernet1/48
  description uplink-fw01
  switchport mode trunk
  switchport trunk allowed vlan 10,20,30,40,50,60
  no shutdown
 
interface mgmt0
  vrf member management
 
ntp server 10.20.0.123 use-vrf default
logging server 10.20.0.60
 
 
sw-core01# copy running-config startup-config
[########################################] 100%
Copy complete, now saving to disk (please wait)...
Copy complete.
sw-core01# 
```

### 100. One job on sixteen GPUs

### 101. Lab: a partition for four nodes, and sixteen GPUs talking
- Step F.4
  - Create the partition for multi-node jobs.
  - Create the QOS and give it to account qm-defect.
  - As the researcher: run hostname on four nodes with one command.
  - Submit the NCCL test and read its log: which network, how many GB/s.
```bash
# Creating new partition on mgmt01
ops@mgmt01:~/server-infrastructure$ sudo scontrol create PartitionName=multi Nodes=gpu[01-04] MaxTime=12:00:00 PriorityTier=20 PriorityJobFactor=20 AllowAccounts=qm-defect State=UP
ops@mgmt01:~/server-infrastructure$ scontrol show partition multi
PartitionName=multi
   AllowGroups=ALL AllowAccounts=qm-defect AllowQos=ALL
   AllocNodes=ALL Default=NO QoS=N/A
   DefaultTime=NONE DisableRootJobs=NO ExclusiveUser=NO GraceTime=0 Hidden=NO
   MaxNodes=UNLIMITED MaxTime=12:00:00 MinNodes=0 LLN=NO MaxCPUsPerNode=UNLIMITED MaxCPUsPerSocket=UNLIMITED
   Nodes=gpu[01-04]
   PriorityJobFactor=20 PriorityTier=20 RootOnly=NO ReqResv=NO OverSubscribe=NO
   OverTimeLimit=NONE PreemptMode=OFF
   State=UP TotalCPUs=256 TotalNodes=4 SelectTypeParameters=NONE
   JobDefaults=(null)
   DefMemPerNode=UNLIMITED MaxMemPerNode=UNLIMITED
   TRES=cpu=256,mem=2014G,node=4,billing=256,gres/gpu=16
 
ops@mgmt01:~/server-infrastructure$ sudo sacctmgr -i add qos scale MaxTRESPerUser=gres/gpu=16
 Adding QOS(s)
  scale
 Settings
  Description    = scale
  MaxTRESPerUser = gres/gpu=16
ops@mgmt01:~/server-infrastructure$ sudo sacctmgr -i modify account qm-defect set qos=scale
 Modified account associations...
  C = quill   A = qm-defect
ops@mgmt01:~/server-infrastructure$ sacctmgr show assoc format=account,user,qos,maxtrespu
   Account       User        QOS   GrpTRES MaxTRESPU
---------- ---------- ---------- --------- ---------
      root                normal                    
   qm-test              research
   qm-test        mei   research           gres/gpu=2
 qm-search              research
 qm-search        mei   research           gres/gpu=2
 qm-assist              research
 qm-assist        mei   research           gres/gpu=2
 qm-defect                 scale
 qm-defect        mei      scale           gres/gpu=16
ops@mgmt01:~/server-infrastructure$ sinfo
PARTITION AVAIL  TIMELIMIT  NODES  STATE NODELIST
gpu*         up 2-00:00:00      4   idle gpu[01-04]
multi        up   12:00:00      4   idle gpu[01-04]
ops@mgmt01:~/server-infrastructure$ 
# Research workstation
mei@ws-research01:~/qm-defect/train-kit$ cd ~/qm-defect/train-kit
mei@ws-research01:~/qm-defect/train-kit$ cat defect-ddp.sbatch
#!/bin/bash
#SBATCH --job-name=defect
#SBATCH --account=qm-defect
#SBATCH --partition=gpu
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=logs/defect_%j.out
 
set -euo pipefail
# The same training on two GPUs: torchrun starts one process per GPU, each sees
# half of the data every epoch, gradients are averaged (DistributedDataParallel).
# Data workers are per process: 2 x 8 = the 16 CPUs requested above.
RUN=${RUN:-defect-ddp}
srun apptainer exec --nv --bind /mnt/research/qm-defect:/work \
     /mnt/models/containers/research/pytorch_2.15-cuda12.6.sif \
  torchrun --nproc_per_node=2 /work/train-kit/train_defect.py --data /work/qm-parts --out "/work/runs/$RUN" \
    --epochs 40 --batch 256 --workers 8 --amp
mei@ws-research01:~/qm-defect/train-kit$ JOB=$(sbatch --parsable defect-ddp.sbatch)
mei@ws-research01:~/qm-defect/train-kit$ sleep 480
mei@ws-research01:~/qm-defect/train-kit$ head -n 5 logs/defect_$JOB.out
[defect] torch 2.15.0+cu126 | 2 process(es) | device NVIDIA L40S | amp True | train 32002 val 3999 | image 96x96 | 2.8 M params | batch 256 | workers 8
[defect] epoch 1 | loss 1.2341 | images_per_s 1600.1 | data_wait 0.078 | lr 0.001997 | seconds 20.3 | val_acc 0.7119 | val_f1 0.2114 | gpu_mem_gib 3.12
[defect] epoch 2 | loss 1.0967 | images_per_s 1600.1 | data_wait 0.086 | lr 0.001988 | seconds 20.6 | val_acc 0.7479 | val_f1 0.2937 | gpu_mem_gib 3.12
[defect] epoch 3 | loss 0.9775 | images_per_s 1600.1 | data_wait 0.074 | lr 0.001972 | seconds 20.2 | val_acc 0.7817 | val_f1 0.3625 | gpu_mem_gib 3.12
[defect] epoch 4 | loss 0.8782 | images_per_s 1600.1 | data_wait 0.082 | lr 0.001951 | seconds 20.5 | val_acc 0.8071 | val_f1 0.4269 | gpu_mem_gib 3.12
mei@ws-research01:~/qm-defect/train-kit$ sleep 480
mei@ws-research01:~/qm-defect/train-kit$ sacct -j $JOB
JobID           JobName      State    Elapsed                    AllocTRES 
------------ ---------- ---------- ---------- ---------------------------- 
212              defect  COMPLETED   00:14:20 cpu=16,gres/gpu=2,mem=96G,node=1
mei@ws-research01:~/qm-defect/train-kit$ export RUN=defect-slow
mei@ws-research01:~/qm-defect/train-kit$ export WORKERS=0
mei@ws-research01:~/qm-defect/train-kit$ JOB=$(sbatch --parsable defect.sbatch)
mei@ws-research01:~/qm-defect/train-kit$ sleep 3700
mei@ws-research01:~/qm-defect/train-kit$ sacct -j $JOB
JobID           JobName      State    Elapsed                    AllocTRES 
------------ ---------- ---------- ---------- ---------------------------- 
214              defect    TIMEOUT   01:00:00 cpu=8,gres/gpu=1,mem=48G,node=1
mei@ws-research01:~/qm-defect/train-kit$ tail -n 2 logs/defect_$JOB.out
[defect] epoch 30 | loss 0.2262 | images_per_s 271.2 | data_wait 0.710 | lr 0.000146 | seconds 118.6 | val_acc 0.9531 | val_f1 0.8797 | gpu_mem_gib 3.12
slurmstepd: error: *** JOB 214 ON gpu01 CANCELLED AT 2026-11-10T14:49:48 DUE TO TIME LIMIT ***
mei@ws-research01:~/qm-defect/train-kit$ export WORKERS=8
mei@ws-research01:~/qm-defect/train-kit$ JOB=$(sbatch --parsable defect.sbatch)
mei@ws-research01:~/qm-defect/train-kit$ sleep 600
mei@ws-research01:~/qm-defect/train-kit$ head -n 4 logs/defect_$JOB.out
[defect] resumed from /work/runs/defect-slow/last.pt at epoch 30, best f1 0.8797
[defect] torch 2.15.0+cu126 | 1 process(es) | device NVIDIA L40S | amp True | train 32002 val 3999 | image 96x96 | 2.8 M params | batch 256 | workers 8
[defect] epoch 31 | loss 0.2241 | images_per_s 864.9 | data_wait 0.068 | lr 0.000120 | seconds 37.2 | val_acc 0.9534 | val_f1 0.8819 | gpu_mem_gib 3.12
[defect] epoch 32 | loss 0.2222 | images_per_s 864.9 | data_wait 0.076 | lr 0.000095 | seconds 37.5 | val_acc 0.9536 | val_f1 0.8838 | gpu_mem_gib 3.12
mei@ws-research01:~/qm-defect/train-kit$ tail -n 1 logs/defect_$JOB.out
[defect] done: best val f1 0.8928 -> /work/runs/defect-slow/best.pt
mei@ws-research01:~/qm-defect/train-kit$ sacct -j $JOB
JobID           JobName      State    Elapsed                    AllocTRES 
------------ ---------- ---------- ---------- ---------------------------- 
216              defect  COMPLETED   00:07:10 cpu=8,gres/gpu=1,mem=48G,node=1
mei@ws-research01:~/qm-defect/train-kit$ srun -A qm-assist -N 4 --ntasks-per-node=1 hostname
srun: error: Unable to allocate resources: Requested node configuration is not available
# ✓ PASS (negative test): refused as required. partition gpu and account qm-assist run one node per job.
mei@ws-research01:~/qm-defect/train-kit$ srun -A qm-defect -p multi -N 4 --ntasks-per-node=1 hostname
gpu02
gpu01
gpu04
gpu03
mei@ws-research01:~/qm-defect/train-kit$ cd ~/qm-defect
mei@ws-research01:~/qm-defect$ ls
README.md  ddp-bench.sbatch  kits  logs  nccl-test.sbatch  train-kit
mei@ws-research01:~/qm-defect$ cat nccl-test.sbatch
#!/bin/bash
#SBATCH --job-name=nccl
#SBATCH --account=qm-defect
#SBATCH --partition=multi
#SBATCH --qos=scale
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=4
#SBATCH --time=00:10:00
#SBATCH --output=logs/nccl_%j.out
 
# How fast can 16 GPUs on four nodes exchange data? NVIDIA's nccl-tests, one process per GPU.
# --ntasks-per-node=4   sixteen MPI processes; srun --mpi=pmix starts them and tells them about each other
# -b 8M -e 512M -f 2    message sizes from 8 MB to 512 MB, doubling;  -g 1  one GPU per process
set -euo pipefail
IMG=/mnt/models/containers/research/train-kits_2026.11.sif
export NCCL_IB_HCA="=mlx5_2:1" NCCL_SOCKET_IFNAME="=ens3f0np0" NCCL_IB_TC=96
export NCCL_DEBUG=INFO      # print which network NCCL chose
 
srun --mpi=pmix apptainer exec --nv "$IMG" /opt/nccl-tests/build/all_reduce_perf -b 8M -e 512M -f 2 -g 1
mei@ws-research01:~/qm-defect$ JOB=$(sbatch --parsable nccl-test.sbatch)
mei@ws-research01:~/qm-defect$ squeue -u mei
             JOBID PARTITION     NAME     USER ST       TIME  NODES NODELIST(REASON)
               219     multi nccl     mei       R      04:07      4 gpu[01-04]
mei@ws-research01:~/qm-defect$ sleep 300
mei@ws-research01:~/qm-defect$ cat logs/nccl_$JOB.out
# nThread 1 nGpus 1 minBytes 8388608 maxBytes 536870912 step: 2(factor) warmup iters: 5 iters: 20 agg iters: 1 validation: 1 graph: 0
#
# Using devices
#  Rank  0 Group  0 Pid 412233 on      gpu01 device  0 [0x17] NVIDIA L40S
#  Rank  1 Group  0 Pid 412234 on      gpu01 device  1 [0x65] NVIDIA L40S
#  Rank  2 Group  0 Pid 412235 on      gpu01 device  2 [0xb1] NVIDIA L40S
#  Rank  3 Group  0 Pid 412236 on      gpu01 device  3 [0xca] NVIDIA L40S
#  Rank  4 Group  0 Pid 413210 on      gpu02 device  0 [0x17] NVIDIA L40S
#  Rank  5 Group  0 Pid 413211 on      gpu02 device  1 [0x65] NVIDIA L40S
#  Rank  6 Group  0 Pid 413212 on      gpu02 device  2 [0xb1] NVIDIA L40S
#  Rank  7 Group  0 Pid 413213 on      gpu02 device  3 [0xca] NVIDIA L40S
#  Rank  8 Group  0 Pid 414187 on      gpu03 device  0 [0x17] NVIDIA L40S
#  Rank  9 Group  0 Pid 414188 on      gpu03 device  1 [0x65] NVIDIA L40S
#  Rank 10 Group  0 Pid 414189 on      gpu03 device  2 [0xb1] NVIDIA L40S
#  Rank 11 Group  0 Pid 414190 on      gpu03 device  3 [0xca] NVIDIA L40S
#  Rank 12 Group  0 Pid 415164 on      gpu04 device  0 [0x17] NVIDIA L40S
#  Rank 13 Group  0 Pid 415165 on      gpu04 device  1 [0x65] NVIDIA L40S
#  Rank 14 Group  0 Pid 415166 on      gpu04 device  2 [0xb1] NVIDIA L40S
#  Rank 15 Group  0 Pid 415167 on      gpu04 device  3 [0xca] NVIDIA L40S
gpu01:412233:412233 [0] NCCL INFO NET/IB : Using [0]mlx5_2:1/RoCE [RO]; OOB ens3f0np0:10.60.0.11<0>
gpu01:412233:412233 [0] NCCL INFO Using network IB
gpu02:413210:413210 [0] NCCL INFO NET/IB : Using [0]mlx5_2:1/RoCE [RO]; OOB ens3f0np0:10.60.0.12<0>
gpu02:413210:413210 [0] NCCL INFO Using network IB
gpu03:414187:414187 [0] NCCL INFO NET/IB : Using [0]mlx5_2:1/RoCE [RO]; OOB ens3f0np0:10.60.0.13<0>
gpu03:414187:414187 [0] NCCL INFO Using network IB
gpu04:415164:415164 [0] NCCL INFO NET/IB : Using [0]mlx5_2:1/RoCE [RO]; OOB ens3f0np0:10.60.0.14<0>
gpu04:415164:415164 [0] NCCL INFO Using network IB
#
#                                                              out-of-place                       in-place          
#       size         count      type   redop    root     time   algbw   busbw #wrong     time   algbw   busbw #wrong
#        (B)    (elements)                               (us)  (GB/s)  (GB/s)            (us)  (GB/s)  (GB/s)       
     8388608       2097152     float     sum      -1   9783.1    0.86    1.61      0   9686.2    0.87    1.62      0
    16777216       4194304     float     sum      -1  17581.2    0.95    1.79      0  17407.1    0.96    1.81      0
    33554432       8388608     float     sum      -1  31923.8    1.05    1.97      0  31607.7    1.06    1.99      0
    67108864      16777216     float     sum      -1  58462.8    1.15    2.15      0  57884.0    1.16    2.17      0
   134217728      33554432     float     sum      -1   107831    1.24    2.33      0   106764    1.26    2.36      0
   268435456      67108864     float     sum      -1   200099    1.34    2.52      0   198118    1.35    2.54      0
   536870912     134217728     float     sum      -1   388193    1.38    2.59      0   384349    1.40    2.62      0
# Out of bounds values : 0 OK
# Avg bus bandwidth    : 2.14816
#
mei@ws-research01:~/qm-defect$ 
```

### 102. Modelled scaling: one, two and four nodes

### 103. Lab: one script on one, two and four nodes
- Step F.5
  - Read the job script: nodes, GPUs per node, where the launchers meet, the NCCL lines.
  - Run on 1 node, wait for an epoch, read images_per_s, cancel.
  - The same on 2 nodes and on 4.
  - Compare the three numbers on the Fabric screen.
```bash
mei@ws-research01:~/qm-defect$ cd ~/qm-defect
mei@ws-research01:~/qm-defect$ cat kits/vit/vit-4node.sbatch
#!/bin/bash
#SBATCH --job-name=vit4
#SBATCH --account=qm-defect
#SBATCH --partition=multi
#SBATCH --qos=scale
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=48
#SBATCH --mem=0
#SBATCH --time=12:00:00
#SBATCH --output=logs/vit4_%j.out
 
# The defect spotter as a ViT-B/16 on 16 GPUs: four nodes, four GPUs each, gradients exchanged over the RoCE fabric (VLAN 60).
# --nodes=4 --ntasks-per-node=1   srun starts one launcher (torchrun) on each node
# --gres=gpu:4                    GPUs per node, not in total
# --mem=0                         all the memory of each node
set -euo pipefail
IMG=/mnt/models/containers/research/train-kits_2026.11.sif
RUN=/work/runs/vit-4node
 
# Every torchrun must meet at one address: the first node of the allocation, on its fabric name.
HEAD=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
 
# NCCL carries the gradients. Point it at the fabric card, or it may pick the 25G data port or plain TCP.
export NCCL_IB_HCA="=mlx5_2:1"            # the RDMA device of the fabric port ("=" means exact match)
export NCCL_SOCKET_IFNAME="=ens3f0np0"    # the same port for NCCL's own set-up traffic
export NCCL_IB_TC=96                      # DSCP 24, the lossless class on the switch (traffic class = DSCP x 4)
export NCCL_DEBUG=WARN                    # set to INFO once to see "NET/IB : Using ... RoCE" in the log
 
srun apptainer exec --nv --bind /mnt/research/qm-defect:/work "$IMG" \
     torchrun --nnodes="$SLURM_NNODES" --nproc-per-node=4 \
       --rdzv-id="$SLURM_JOB_ID" --rdzv-backend=c10d --rdzv-endpoint="$HEAD-fab:29400" \
       /work/kits/vit/train_vit.py --preset base --data /work/qm-parts --out "$RUN" \
       --epochs 300 --batch-size 256 --workers 10 --amp
mei@ws-research01:~/qm-defect$ JOB=$(sbatch --parsable --nodes=1 kits/vit/vit-4node.sbatch)
mei@ws-research01:~/qm-defect$ sleep 1200
mei@ws-research01:~/qm-defect$ squeue -u mei
             JOBID PARTITION     NAME     USER ST       TIME  NODES NODELIST(REASON)
               221     multi vit4     mei       R      24:14      1 gpu01
mei@ws-research01:~/qm-defect$ tail -n 2 logs/vit4_$JOB.out
[vit] step 1209 | epoch 39 | loss 3.3745 | images_per_s 2494.4 | data_wait 0.022 | seconds 12.9 | val_top1 0.4791
[vit] step 1240 | epoch 40 | loss 3.3311 | images_per_s 2475.7 | data_wait 0.021 | seconds 12.9 | val_top1 0.4864
mei@ws-research01:~/qm-defect$ scancel $JOB
mei@ws-research01:~/qm-defect$ JOB=$(sbatch --parsable --nodes=2 kits/vit/vit-4node.sbatch)
mei@ws-research01:~/qm-defect$ sleep 900
mei@ws-research01:~/qm-defect$ squeue -u mei
             JOBID PARTITION     NAME     USER ST       TIME  NODES NODELIST(REASON)
               223     multi vit4     mei       R      19:14      2 gpu[01-02]
mei@ws-research01:~/qm-defect$ tail -n 2 logs/vit4_$JOB.out
[vit] step 525 | epoch 35 | loss 3.5634 | images_per_s 3766.0 | data_wait 0.022 | seconds 8.5 | val_top1 0.4478
[vit] step 540 | epoch 36 | loss 3.5138 | images_per_s 3784.9 | data_wait 0.021 | seconds 8.5 | val_top1 0.4559
mei@ws-research01:~/qm-defect$ scancel $JOB
mei@ws-research01:~/qm-defect$ JOB=$(sbatch --parsable kits/vit/vit-4node.sbatch)
mei@ws-research01:~/qm-defect$ sleep 600
mei@ws-research01:~/qm-defect$ squeue -u mei
             JOBID PARTITION     NAME     USER ST       TIME  NODES NODELIST(REASON)
               225     multi vit4     mei       R      14:14      4 gpu[01-04]
mei@ws-research01:~/qm-defect$ scontrol show job $JOB
JobId=225 JobName=vit4
   UserId=mei(20417) GroupId=researchers(20000) MCS_label=N/A
   Priority=4294901225 Nice=0 Account=qm-defect QOS=scale
   JobState=RUNNING Reason=None Dependency=(null)
   Requeue=0 Restarts=0 BatchFlag=1 Reboot=0 ExitCode=0:0
   RunTime=00:14:21 TimeLimit=12:00:00 TimeMin=N/A
   SubmitTime=2026-11-10T16:44:52 EligibleTime=2026-11-10T16:44:52
   AccrueTime=2026-11-10T16:44:52
   StartTime=2026-11-10T16:44:52 EndTime=2026-11-11T04:44:52 Deadline=N/A
   SuspendTime=None SecsPreSuspend=0 LastSchedEval=2026-11-10T16:59:13 Scheduler=Main
   Partition=multi AllocNode:Sid=ws-research01:3317
   ReqNodeList=(null) ExcNodeList=(null)
   NodeList=gpu[01-04]
   BatchHost=gpu01
   NumNodes=4 NumCPUs=192 NumTasks=4 CPUs/Task=48 ReqB:S:C:T=0:0:*:*
   ReqTRES=cpu=192,mem=1920G,node=4,billing=192,gres/gpu=16
   AllocTRES=cpu=192,mem=1920G,node=4,billing=192,gres/gpu=16
   Socks/Node=* NtasksPerN:B:S:C=1:0:*:* CoreSpec=*
   MinCPUsNode=48 MinMemoryNode=0 MinTmpDiskNode=0
   Features=(null) DelayBoot=00:00:00
   OverSubscribe=OK Contiguous=0 Licenses=(null) Network=(null)
   Command=/home/mei/qm-defect/kits/vit/vit-4node.sbatch
   WorkDir=/home/mei/qm-defect
   StdErr=/home/mei/qm-defect/logs/vit4_225.out
   StdIn=/dev/null
   StdOut=/home/mei/qm-defect/logs/vit4_225.out
   Power=
   TresPerNode=gres:gpu:4
 
mei@ws-research01:~/qm-defect$ tail -n 2 logs/vit4_$JOB.out
[vit] step 203 | epoch 29 | loss 3.8985 | images_per_s 6777.4 | data_wait 0.024 | seconds 4.7 | val_top1 0.3949
[vit] step 210 | epoch 30 | loss 3.8379 | images_per_s 6726.7 | data_wait 0.023 | seconds 4.7 | val_top1 0.4043
mei@ws-research01:~/qm-defect$ scancel $JOB
mei@ws-research01:~/qm-defect$ tail -n 2 logs/vit4_$JOB.out
[vit] stopping on SIGTERM: checkpoint saved at step 217; submit again to resume
slurmstepd: error: *** JOB 225 ON gpu01 CANCELLED AT 2026-11-10T16:59:27 ***
mei@ws-research01:~/qm-defect$ 
```

### 104. Long jobs and shared queues: requeue and preemption
- What if a job exceeds the quota limit

### 105. Lab: a job that requeues itself, and a job that pushes others aside
- Step F.8 & F.9
  - Read the job script: --requeue, --signal, the trap, the background step.
  - Submit with a one-hour limit instead of twelve, so the lab shows several runs, and let two and a half hours pass.
  - Count the restarts and read the log around a requeue.
  - Read what the usage did to your fair-share factor, and how a waiting job is ranked.
```bash
mei@ws-research01:~/qm-defect$ cat kits/mae/mae.sbatch
#!/bin/bash
#SBATCH --job-name=mae
#SBATCH --account=qm-defect
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@180
#SBATCH --open-mode=append
#SBATCH --output=logs/mae_%j.out
 
# Masked-autoencoder pre-training for the defect spotter on the qm-parts images: about 13 hours on two GPUs,
# on a cluster where one job may hold GPUs for 12 hours.
# --signal=B:USR1@180  Slurm signals this shell 180 s before the time limit.
# The trap asks Slurm to requeue the job. Slurm then stops the step with SIGTERM; the script saves a checkpoint
# and exits; the job goes back in the queue under the same job ID and resumes from last.pt when it starts again.
# --open-mode=append   every run of the job adds to the same log file.
set -euo pipefail
IMG=/mnt/models/containers/research/train-kits_2026.11.sif
 
trap 'echo "[mae.sbatch] time limit in 180 s: requeue $SLURM_JOB_ID (run $SLURM_RESTART_COUNT)"; scontrol requeue "$SLURM_JOB_ID"' USR1
 
srun apptainer exec --nv --bind /mnt/research/qm-defect:/work "$IMG" \
     torchrun --nproc-per-node="$SLURM_GPUS_ON_NODE" /work/kits/mae/train_mae.py \
       --data /work/qm-parts --out /work/runs/mae --epochs 2400 --batch-size 512 --workers 6 &
wait $!        # bash runs the trap only while it waits, so the step runs in the background
mei@ws-research01:~/qm-defect$ JOB=$(sbatch --parsable --time=01:00:00 kits/mae/mae.sbatch)
mei@ws-research01:~/qm-defect$ sleep 1800
mei@ws-research01:~/qm-defect$ squeue -u mei
             JOBID PARTITION     NAME     USER ST       TIME  NODES NODELIST(REASON)
               227       gpu mae      mei       R      34:14      1 gpu01
mei@ws-research01:~/qm-defect$ sleep 7200 
mei@ws-research01:~/qm-defect$ scontrol show job $JOB
JobId=227 JobName=mae
   UserId=mei(20417) GroupId=researchers(20000) MCS_label=N/A
   Priority=4294901227 Nice=0 Account=qm-defect QOS=scale
   JobState=RUNNING Reason=None Dependency=(null)
   Requeue=1 Restarts=2 BatchFlag=1 Reboot=0 ExitCode=0:0
   RunTime=00:39:35 TimeLimit=01:00:00 TimeMin=N/A
   SubmitTime=2026-11-10T17:00:02 EligibleTime=2026-11-10T17:00:02
   AccrueTime=2026-11-10T17:00:02
   StartTime=2026-11-10T18:55:02 EndTime=2026-11-10T19:52:02 Deadline=N/A
   SuspendTime=None SecsPreSuspend=0 LastSchedEval=2026-11-10T19:34:37 Scheduler=Main
   Partition=gpu AllocNode:Sid=ws-research01:3317
   ReqNodeList=(null) ExcNodeList=(null)
   NodeList=gpu01
   BatchHost=gpu01
   NumNodes=1 NumCPUs=16 NumTasks=1 CPUs/Task=16 ReqB:S:C:T=0:0:*:*
   ReqTRES=cpu=16,mem=64G,node=1,billing=16,gres/gpu=2
   AllocTRES=cpu=16,mem=64G,node=1,billing=16,gres/gpu=2
   Socks/Node=* NtasksPerN:B:S:C=1:0:*:* CoreSpec=*
   MinCPUsNode=16 MinMemoryNode=64G MinTmpDiskNode=0
   Features=(null) DelayBoot=00:00:00
   OverSubscribe=OK Contiguous=0 Licenses=(null) Network=(null)
   Command=/home/mei/qm-defect/kits/mae/mae.sbatch
   WorkDir=/home/mei/qm-defect
   StdErr=/home/mei/qm-defect/logs/mae_227.out
   StdIn=/dev/null
   StdOut=/home/mei/qm-defect/logs/mae_227.out
   Power=
   TresPerNode=gres:gpu:2
 
mei@ws-research01:~/qm-defect$ cat logs/mae_$JOB.out
[mae] torch 2.15.0+cu126 | 2 process(es) | device cuda | 2.9 M params | images 40000 | mask 75% | batch 512 x 2 | 2400 epochs = 93600 steps
[mae] step 39 | epoch 1 | loss 0.09732 | images_per_s 1987.4 | seconds 20.1
[mae] step 78 | epoch 2 | loss 0.09587 | images_per_s 1987.4 | seconds 20.1
  ... 164 epochs ...
[mae] step 6513 | epoch 167 | loss 0.03972 | images_per_s 1987.4 | seconds 20.1
[mae] step 6552 | epoch 168 | loss 0.03970 | images_per_s 1987.4 | seconds 20.1
[mae.sbatch] time limit in 180 s: requeue 227 (run 0)
[mae] stopping on SIGTERM: checkpoint saved at step 6552 of 93600; exit code 0 so the job script can requeue
slurmstepd: error: *** JOB 227 ON gpu01 CANCELLED AT 2026-11-10T17:57:02 DUE TO JOB REQUEUE ***
[mae] resumed from /work/runs/mae/last.pt at epoch 168, step 6552 (7% of the run)
[mae] torch 2.15.0+cu126 | 2 process(es) | device cuda | 2.9 M params | images 40000 | mask 75% | batch 512 x 2 | 2400 epochs = 93600 steps
[mae] step 6591 | epoch 169 | loss 0.03968 | images_per_s 1987.4 | seconds 20.1
[mae] step 6630 | epoch 170 | loss 0.03966 | images_per_s 1987.4 | seconds 20.1
  ... 165 epochs ...
[mae] step 13104 | epoch 336 | loss 0.03881 | images_per_s 1987.4 | seconds 20.1
[mae] step 13143 | epoch 337 | loss 0.03881 | images_per_s 1987.4 | seconds 20.1
[mae.sbatch] time limit in 180 s: requeue 227 (run 1)
[mae] stopping on SIGTERM: checkpoint saved at step 13143 of 93600; exit code 0 so the job script can requeue
slurmstepd: error: *** JOB 227 ON gpu01 CANCELLED AT 2026-11-10T18:54:32 DUE TO JOB REQUEUE ***
[mae] resumed from /work/runs/mae/last.pt at epoch 337, step 13143 (14% of the run)
[mae] torch 2.15.0+cu126 | 2 process(es) | device cuda | 2.9 M params | images 40000 | mask 75% | batch 512 x 2 | 2400 epochs = 93600 steps
[mae] step 13182 | epoch 338 | loss 0.03881 | images_per_s 1987.4 | seconds 20.1
[mae] step 13221 | epoch 339 | loss 0.03881 | images_per_s 1987.4 | seconds 20.1
  ... 112 epochs ...
[mae] step 17628 | epoch 452 | loss 0.03880 | images_per_s 1987.4 | seconds 20.1
[mae] step 17667 | epoch 453 | loss 0.03880 | images_per_s 1987.4 | seconds 20.1
mei@ws-research01:~/qm-defect$ sshare
Account                    User  RawShares  NormShares    RawUsage  EffectvUsage  FairShare 
-------------------- ---------- ---------- ----------- ----------- ------------- ---------- 
root                                          0.000000      638172      1.000000            
 qm-assist                               1    0.250000       38596      0.060479   0.845622 
  qm-assist                 mei          1    0.250000       38596      0.060479   0.845622 
 qm-defect                               1    0.250000      599576      0.939521   0.073910 
  qm-defect                 mei          1    0.250000      599576      0.939521   0.073910 
 qm-search                               1    0.250000           0      0.000000   1.000000 
  qm-search                 mei          1    0.250000           0      0.000000   1.000000 
 qm-test                                 1    0.250000           0      0.000000   1.000000 
  qm-test                   mei          1    0.250000           0      0.000000   1.000000 
mei@ws-research01:~/qm-defect$ JOB2=$(sbatch --parsable kits/vit/vit-4node.sbatch)
mei@ws-research01:~/qm-defect$ sprio
          JOBID PARTITION   PRIORITY       SITE        AGE  FAIRSHARE    JOBSIZE  PARTITION        QOS
            229 multi          11739          0          0        739       1000      10000          0
mei@ws-research01:~/qm-defect$ scancel $JOB2
mei@ws-research01:~/qm-defect$ scancel $JOB
mei@ws-research01:~/qm-defect$ 
```
- Start a branch and add the multi partition and the two preemption lines to slurm.conf in the repository.
- Push the file: the first attempt fails the check, read why.
- Commit the corrected file, then push it.
- As the researcher: start small jobs, then the four-node job.
- See the small jobs requeued, read the line in their log, then let them finish.
```bash
# on mgmt01
ops@mgmt01:~/server-infrastructure$ cd ~/server-infrastructure
ops@mgmt01:~/server-infrastructure$ grep -n Partition files/slurm/slurm.conf
PriorityWeightPartition=10000
PartitionName=gpu Nodes=gpu[01-04] Default=YES MaxNodes=1 MaxTime=2-00:00:00 PriorityJobFactor=1 State=UP
ops@mgmt01:~/server-infrastructure$ git checkout -b chg-slurm-multi-preempt
Switched to a new branch 'chg-slurm-multi-preempt'
ops@mgmt01:~/server-infrastructure$ echo 'PartitionName=multi Nodes=gpu[01-04] MaxTime=12:00:00 PriorityTier=20 PriorityJobFactor=20 PreemptMode=OFF AllowAccounts=qm-defect State=UP' >> files/slurm/slurm.conf
ops@mgmt01:~/server-infrastructure$ echo 'PreemptType=preempt/partition_prio' >> files/slurm/slurm.conf
ops@mgmt01:~/server-infrastructure$ cat bin/slurm-push.sh
#!/usr/bin/env bash
# Check files/slurm/slurm.conf in this repository, then copy it to the controller and every compute node and
# tell the running daemons to read it again. Nothing is copied if the check fails. Every node must hold the
# same file, or slurmd refuses to register.
set -euo pipefail
conf=files/slurm/slurm.conf
scontrol show config >/dev/null            # stop here if the controller is not answering
 
fail() { echo "$1"; echo "scontrol: error: slurm.conf was NOT pushed"; exit 1; }
# every Preempt line must be a value Slurm knows
bad=$(grep -E "^Preempt(Type|Mode)=" "$conf" | grep -Ev "^PreemptType=preempt/(partition_prio|none|qos)$|^PreemptMode=(OFF|REQUEUE|CANCEL|SUSPEND,GANG)$" | head -n 1 || true)
[ -z "$bad" ] || fail "slurmctld: error: Invalid value in slurm.conf: $bad"
# preempting by partition priority needs a PreemptMode: what happens to the job that loses
if grep -q "^PreemptType=preempt/partition_prio$" "$conf" && ! grep -Eq "^PreemptMode=(REQUEUE|CANCEL)$" "$conf"; then
  fail "slurmctld: fatal: PreemptType and PreemptMode values incompatible"
fi
 
ansible all -b -m copy -a "src=$conf dest=/etc/slurm/slurm.conf mode=0644"
sudo install -m 644 "$conf" /etc/slurm/slurm.conf
sudo scontrol reconfigure
ops@mgmt01:~/server-infrastructure$ ./bin/slurm-push.sh
slurmctld: fatal: PreemptType and PreemptMode values incompatible
scontrol: error: slurm.conf was NOT pushed
# ✓ PASS (negative test): refused as required. PreemptType without PreemptMode is not a valid configuration.
ops@mgmt01:~/server-infrastructure$ echo 'PreemptMode=REQUEUE' >> files/slurm/slurm.conf
ops@mgmt01:~/server-infrastructure$ git commit -am "Slurm: partition multi, preemption"
[chg-slurm-multi-preempt e41b7d2] Slurm: partition multi, preemption
 1 file changed, 1 insertion(+)
ops@mgmt01:~/server-infrastructure$ ./bin/slurm-push.sh
gpu01 | CHANGED => slurm.conf
gpu02 | CHANGED => slurm.conf
gpu03 | CHANGED => slurm.conf
gpu04 | CHANGED => slurm.conf
mgmt01: /etc/slurm/slurm.conf installed
scontrol reconfigure: done
# ✗ FAIL (negative test): this should have been refused. PreemptType without PreemptMode is not a valid configuration. - ? instruction demo works OK
ops@mgmt01:~/server-infrastructure$ scontrol show config | grep Preempt
PreemptMode             = REQUEUE
PreemptType             = preempt/partition_prio
# on research workstatin
mei@ws-research01:~/qm-defect$ cd ~/qm-search
mei@ws-research01:~/qm-search$ A=$(sbatch --parsable embed-array.sbatch)
mei@ws-research01:~/qm-search$ squeue -u mei
             JOBID PARTITION     NAME     USER ST       TIME  NODES NODELIST(REASON)
             231_1       gpu embed    mei       R      04:07      1 gpu01
             231_2       gpu embed    mei       R      04:07      1 gpu01
             231_3       gpu embed    mei      PD       0:00      1 (QOSMaxGRESPerUser)
             231_4       gpu embed    mei      PD       0:00      1 (QOSMaxGRESPerUser)
             231_5       gpu embed    mei      PD       0:00      1 (QOSMaxGRESPerUser)
             231_6       gpu embed    mei      PD       0:00      1 (QOSMaxGRESPerUser)
             231_7       gpu embed    mei      PD       0:00      1 (QOSMaxGRESPerUser)
             231_8       gpu embed    mei      PD       0:00      1 (QOSMaxGRESPerUser)
mei@ws-research01:~/qm-search$ cd ~/qm-defect
mei@ws-research01:~/qm-defect$ JOB=$(sbatch --parsable kits/vit/vit-4node.sbatch)
mei@ws-research01:~/qm-defect$ squeue -u mei
             JOBID PARTITION     NAME     USER ST       TIME  NODES NODELIST(REASON)
             231_1       gpu embed    mei      PD       0:00      1 (Resources)
             231_2       gpu embed    mei      PD       0:00      1 (Resources)
             231_3       gpu embed    mei      PD       0:00      1 (Resources)
             231_4       gpu embed    mei      PD       0:00      1 (Resources)
             231_5       gpu embed    mei      PD       0:00      1 (Resources)
             231_6       gpu embed    mei      PD       0:00      1 (Resources)
             231_7       gpu embed    mei      PD       0:00      1 (Resources)
             231_8       gpu embed    mei      PD       0:00      1 (Resources)
               233     multi vit4     mei       R      04:07      4 gpu[01-04]
mei@ws-research01:~/qm-defect$ cat ~/qm-search/logs/embed_${A}_1.out
[embed] task 1 on gpu01 GPU-0 shard=shard-01.jsonl (75 manuals)
[embed] loading /models/Qwen3-Embedding-8B (safetensors, bf16)
[embed] model ready in 34.6 s, VRAM 16.3 / 44.9 GiB
[embed] 25 / 75 manuals embedded
[embed] 50 / 75 manuals embedded
slurmstepd: error: *** JOB 231_1 ON gpu01 CANCELLED AT 2026-11-10T19:41:51 DUE TO PREEMPTION ***
mei@ws-research01:~/qm-defect$ scancel $JOB
mei@ws-research01:~/qm-defect$ sleep 600
mei@ws-research01:~/qm-defect$ sacct -j $A
JobID           JobName      State    Elapsed                    AllocTRES 
------------ ---------- ---------- ---------- ---------------------------- 
231_1             embed  COMPLETED   00:06:00 cpu=8,gres/gpu=1,mem=32G,node=1
231_2             embed  COMPLETED   00:06:00 cpu=8,gres/gpu=1,mem=32G,node=1
231_3             embed    RUNNING   00:04:15 cpu=8,gres/gpu=1,mem=32G,node=1
231_4             embed    RUNNING   00:04:15 cpu=8,gres/gpu=1,mem=32G,node=1
231_5             embed    PENDING   00:00:00 
231_6             embed    PENDING   00:00:00 
231_7             embed    PENDING   00:00:00 
231_8             embed    PENDING   00:00:00 
```

### 106. Keep the record: experiments and usage

### 107. Lab: usage records, MLflow and TensorBoard
- Step 8.10 & F.10
  - List your jobs of today.
  - Check that nothing is still running.
  - Try to list other users' jobs: you only get your own.
```bash
mei@ws-research01:~/qm-defect$ sacct -u mei
     User    Account JobID           JobName      State    Elapsed                    AllocTRES 
--------- ---------- ------------ ---------- ---------- ---------- ---------------------------- 
      mei  qm-assist 116                bash  COMPLETED   00:00:49 cpu=4,gres/gpu=1,mem=16G,node=1
      mei  qm-assist 201                lora  COMPLETED   00:40:00 cpu=16,gres/gpu=2,mem=96G,node=1
      mei  qm-defect 204              defect     FAILED   00:00:25 cpu=8,gres/gpu=1,mem=48G,node=1
      mei  qm-defect 207              defect  CANCELLED   00:07:21 cpu=8,gres/gpu=1,mem=48G,node=1
      mei  qm-defect 209              defect  COMPLETED   00:23:49 cpu=8,gres/gpu=1,mem=48G,node=1
      mei  qm-defect 212              defect  COMPLETED   00:14:20 cpu=16,gres/gpu=2,mem=96G,node=1
      mei  qm-defect 214              defect    TIMEOUT   01:00:00 cpu=8,gres/gpu=1,mem=48G,node=1
      mei  qm-defect 216              defect  COMPLETED   00:07:10 cpu=8,gres/gpu=1,mem=48G,node=1
      mei  qm-defect 219                nccl  COMPLETED   00:07:00 cpu=16,gres/gpu=4,mem=64G,node=1
      mei  qm-defect 221                vit4  CANCELLED   00:24:28 cpu=48,gres/gpu=4,mem=480G,node=1
      mei  qm-defect 223                vit4  CANCELLED   00:19:28 cpu=48,gres/gpu=4,mem=480G,node=1
      mei  qm-defect 225                vit4  CANCELLED   00:14:35 cpu=48,gres/gpu=4,mem=480G,node=1
      mei  qm-defect 227                 mae  CANCELLED   00:40:17 cpu=16,gres/gpu=2,mem=64G,node=1
      mei  qm-defect 229                vit4  CANCELLED   00:00:00 cpu=48,gres/gpu=4,mem=480G,node=1
      mei  qm-search 231_1             embed  COMPLETED   00:06:00 cpu=8,gres/gpu=1,mem=32G,node=1
      mei  qm-search 231_2             embed  COMPLETED   00:06:00 cpu=8,gres/gpu=1,mem=32G,node=1
      mei  qm-search 231_3             embed  COMPLETED   00:06:00 cpu=8,gres/gpu=1,mem=32G,node=1
      mei  qm-search 231_4             embed  COMPLETED   00:06:00 cpu=8,gres/gpu=1,mem=32G,node=1
      mei  qm-search 231_5             embed    RUNNING   00:00:08 cpu=8,gres/gpu=1,mem=32G,node=1
      mei  qm-search 231_6             embed    RUNNING   00:00:08 cpu=8,gres/gpu=1,mem=32G,node=1
      mei  qm-search 231_7             embed    PENDING   00:00:00 
      mei  qm-search 231_8             embed    PENDING   00:00:00 
      mei  qm-defect 233                vit4  CANCELLED   00:04:21 cpu=48,gres/gpu=4,mem=480G,node=1
      mei  qm-defect 235                vit4     FAILED   00:00:48 cpu=48,gres/gpu=4,mem=480G,node=1
      mei  qm-defect 237                vit4  CANCELLED   00:25:21 cpu=48,gres/gpu=4,mem=480G,node=1
mei@ws-research01:~/qm-defect$ squeue -u mei
             JOBID PARTITION     NAME     USER ST       TIME  NODES NODELIST(REASON)
             231_5       gpu embed    mei       R      04:15      1 gpu01
             231_6       gpu embed    mei       R      04:15      1 gpu01
             231_7       gpu embed    mei      PD       0:00      1 (QOSMaxGRESPerUser)
             231_8       gpu embed    mei      PD       0:00      1 (QOSMaxGRESPerUser)
mei@ws-research01:~/qm-defect$ sacct -a
     User    Account JobID           JobName      State    Elapsed                    AllocTRES 
--------- ---------- ------------ ---------- ---------- ---------- ---------------------------- 
      mei  qm-assist 116                bash  COMPLETED   00:00:49 cpu=4,gres/gpu=1,mem=16G,node=1
      mei  qm-assist 201                lora  COMPLETED   00:40:00 cpu=16,gres/gpu=2,mem=96G,node=1
      mei  qm-defect 204              defect     FAILED   00:00:25 cpu=8,gres/gpu=1,mem=48G,node=1
      mei  qm-defect 207              defect  CANCELLED   00:07:21 cpu=8,gres/gpu=1,mem=48G,node=1
      mei  qm-defect 209              defect  COMPLETED   00:23:49 cpu=8,gres/gpu=1,mem=48G,node=1
      mei  qm-defect 212              defect  COMPLETED   00:14:20 cpu=16,gres/gpu=2,mem=96G,node=1
      mei  qm-defect 214              defect    TIMEOUT   01:00:00 cpu=8,gres/gpu=1,mem=48G,node=1
      mei  qm-defect 216              defect  COMPLETED   00:07:10 cpu=8,gres/gpu=1,mem=48G,node=1
      mei  qm-defect 219                nccl  COMPLETED   00:07:00 cpu=16,gres/gpu=4,mem=64G,node=1
      mei  qm-defect 221                vit4  CANCELLED   00:24:28 cpu=48,gres/gpu=4,mem=480G,node=1
      mei  qm-defect 223                vit4  CANCELLED   00:19:28 cpu=48,gres/gpu=4,mem=480G,node=1
      mei  qm-defect 225                vit4  CANCELLED   00:14:35 cpu=48,gres/gpu=4,mem=480G,node=1
      mei  qm-defect 227                 mae  CANCELLED   00:40:17 cpu=16,gres/gpu=2,mem=64G,node=1
      mei  qm-defect 229                vit4  CANCELLED   00:00:00 cpu=48,gres/gpu=4,mem=480G,node=1
      mei  qm-search 231_1             embed  COMPLETED   00:06:00 cpu=8,gres/gpu=1,mem=32G,node=1
      mei  qm-search 231_2             embed  COMPLETED   00:06:00 cpu=8,gres/gpu=1,mem=32G,node=1
      mei  qm-search 231_3             embed  COMPLETED   00:06:00 cpu=8,gres/gpu=1,mem=32G,node=1
      mei  qm-search 231_4             embed  COMPLETED   00:06:00 cpu=8,gres/gpu=1,mem=32G,node=1
      mei  qm-search 231_5             embed    RUNNING   00:04:22 cpu=8,gres/gpu=1,mem=32G,node=1
      mei  qm-search 231_6             embed    RUNNING   00:04:22 cpu=8,gres/gpu=1,mem=32G,node=1
      mei  qm-search 231_7             embed    PENDING   00:00:00 
      mei  qm-search 231_8             embed    PENDING   00:00:00 
      mei  qm-defect 233                vit4  CANCELLED   00:04:21 cpu=48,gres/gpu=4,mem=480G,node=1
      mei  qm-defect 235                vit4     FAILED   00:00:48 cpu=48,gres/gpu=4,mem=480G,node=1
      mei  qm-defect 237                vit4  CANCELLED   00:25:21 cpu=48,gres/gpu=4,mem=480G,node=1
mei@ws-research01:~/qm-defect$ 
```
  - Copy the two unit files to portal01 and install both programs into one Python environment, from the mirror.
  - Install the units, start the services, check that they answer.
  - As the researcher: a job with a wrong tracking address fails at once. Read why.
  - Set the right address and switch TensorBoard on, run the four-node job for a while.
  - Open the run in MLflow, then the curves in TensorBoard.
```bash
# on mgmt01
ops@mgmt01:~/server-infrastructure$ cd ~/server-infrastructure
ops@mgmt01:~/server-infrastructure$ cat files/mlflow/mlflow.service
[Unit]
Description=MLflow tracking server
After=network-online.target
Wants=network-online.target
 
[Service]
# no account to create by hand: systemd makes a throw-away user and gives it /var/lib/mlflow
DynamicUser=yes
StateDirectory=mlflow
ExecStart=/opt/mlflow/bin/mlflow server --host 0.0.0.0 --port 5000 --backend-store-uri sqlite:////var/lib/mlflow/mlflow.db --artifacts-destination /var/lib/mlflow/artifacts
Restart=on-failure
 
[Install]
WantedBy=multi-user.target
ops@mgmt01:~/server-infrastructure$ scp files/mlflow/mlflow.service files/mlflow/tensorboard.service ubuntu@portal01:/tmp/
mlflow.service                                100%  470   412.6KB/s   00:00
tensorboard.service                           100%  421   412.6KB/s   00:00
ops@mgmt01:~/server-infrastructure$ ssh ubuntu@portal01.lab.internal
Welcome to Ubuntu 24.04.3 LTS (GNU/Linux 6.8.0-87-generic x86_64)
 
 * Documentation:  https://help.ubuntu.com
 
Last login: Tue Nov 10 06:41:12 2026 from 10.20.0.41
ubuntu@portal01:~$ sudo python3 -m venv /opt/mlflow
ubuntu@portal01:~$ sudo /opt/mlflow/bin/pip install --no-index --find-links http://mirror.lab.internal/pip/ --trusted-host mirror.lab.internal mlflow==3.6.0 tensorboard==2.20.0
Looking in links: http://mirror.lab.internal/pip/
Collecting mlflow==3.6.0
  Downloading http://mirror.lab.internal/pip/mlflow-3.6.0-py3-none-any.whl (8.9 MB)
Collecting tensorboard==2.20.0
  Downloading http://mirror.lab.internal/pip/tensorboard-2.20.0-py3-none-any.whl (5.5 MB)
  ... 67 dependencies collected from the same wheelhouse ...
Successfully installed mlflow-3.6.0 tensorboard-2.20.0 and 67 dependencies
ubuntu@portal01:~$ sudo install -m 644 /tmp/mlflow.service /etc/systemd/system/mlflow.service
ubuntu@portal01:~$ sudo install -m 644 /tmp/tensorboard.service /etc/systemd/system/tensorboard.service
ubuntu@portal01:~$ sudo systemctl daemon-reload
ubuntu@portal01:~$ sudo systemctl enable --now mlflow tensorboard
Created symlink /etc/systemd/system/multi-user.target.wants/mlflow.service → /etc/systemd/system/mlflow.service.
Created symlink /etc/systemd/system/multi-user.target.wants/tensorboard.service → /etc/systemd/system/tensorboard.service.
ubuntu@portal01:~$ systemctl status mlflow
● mlflow.service - MLflow tracking server
     Loaded: loaded (/etc/systemd/system/mlflow.service; enabled; preset: enabled)
     Active: active (running) since Tue 2026-11-10 19:58:30 UTC; 11s ago
   Main PID: 5210 (mlflow)
      Tasks: 13 (limit: 9443)
     Memory: 212.4M
        CPU: 2.112s
     CGroup: /system.slice/mlflow.service
             └─5210 /opt/mlflow/bin/python3 /opt/mlflow/bin/mlflow server --host 0.0.0.0 --port 5000 --backend-store-uri sqlite:////var/lib/mlflow/mlflow.db --artifacts-destination /var/lib/mlflow/artifacts
ubuntu@portal01:~$ curl -s http://localhost:5000/health
OK
ubuntu@portal01:~$ curl -sI http://localhost:6006/ | head -1
HTTP/1.1 200 OK
ubuntu@portal01:~$ exit
logout
Connection to 10.30.0.60 closed.
# on research workstation
mei@ws-research01:~/qm-defect$ cd ~/qm-defect
mei@ws-research01:~/qm-defect$ export MLFLOW_TRACKING_URI=http://portal01.lab.internal:5001
mei@ws-research01:~/qm-defect$ JOB=$(sbatch --parsable kits/vit/vit-4node.sbatch)
mei@ws-research01:~/qm-defect$ sleep 90
mei@ws-research01:~/qm-defect$ tail -n 2 logs/vit4_$JOB.out
mlflow.exceptions.MlflowException: API request to http://portal01.lab.internal:5001/api/2.0/mlflow/experiments/get-by-name failed with exception HTTPConnectionPool(host='portal01.lab.internal', port=5001): Max retries exceeded with url: /api/2.0/mlflow/experiments/get-by-name?experiment_name=vit (Caused by NewConnectionError: Failed to establish a new connection: [Errno 111] Connection refused)
srun: error: gpu01: task 0: Exited with exit code 1
mei@ws-research01:~/qm-defect$ export MLFLOW_TRACKING_URI=http://portal01.lab.internal:5000
mei@ws-research01:~/qm-defect$ export TENSORBOARD=1
mei@ws-research01:~/qm-defect$ JOB=$(sbatch --parsable kits/vit/vit-4node.sbatch)
mei@ws-research01:~/qm-defect$ sleep 1500
mei@ws-research01:~/qm-defect$ tail -n 1 logs/vit4_$JOB.out
[vit] step 378 | epoch 54 | loss 2.8534 | images_per_s 6777.4 | data_wait 0.023 | seconds 4.7 | val_top1 0.5730
mei@ws-research01:~/qm-defect$ scancel $JOB
```

### 108. Section 9 recap: one job, sixteen GPUs, honest numbers

### Quiz 9: Section 9 quiz: train, from one GPU to sixteen
- If GPU job yields data_wait 0.7, it means 70% of GPU time is spent on waiting for data. Allow more CPUs (--cpus-per-task) so data feeding can be accelerated

## Section 10: Day 2: incidents and the challenge mode

### 109. Hardware faults: a GPU off the bus, bad memory, a failed disk
- Every HW incident: one loop
  - symptom -> evidence -> out of service -> replace -> test again -> back in use

### 110. Lab: three hardware faults, from the suite to the part
- Step 5.6
- See ### 82.

### 111. Configuration faults: keys, certificates, signatures
- Three kinds of trust
  - MUNGE key: slurm daemons
  - certificate: names and addresses
  - signature: kernel module

### 112. Lab: a key, a signature, a certificate
- Step 4.5, 4.2, & 1.8
- Fault active: One node has a different MUNGE key
  - Symptom. sinfo shows gpu03 as down* while the other three are idle. slurmd is running on gpu03.
  - Diagnose
    - mgmt01: sinfo
    - mgmt01: scontrol show node gpu03 | grep -E "State|Reason"
    - mgmt01: cd ~/server-infrastructure
    - mgmt01: ansible -i inventories/production.ini gpu03 -b -m ansible.builtin.shell -a "journalctl -u slurmd | grep -i munge"
  - How to read it. "Munge decode failed: Invalid credential": gpu03 cannot authenticate messages from the controller. Its key differs from the one on mgmt01, as happens when a node is reinstalled and the key is regenerated instead of copied.
  - Fix. Copy the controller key again with the play, then tell Slurm the node may return to service. This cluster has ReturnToService=0, so a node that went down stays down until someone resumes it.
    - mgmt01: cd ~/server-infrastructure
    - mgmt01: ansible-playbook -i inventories/production.ini playbooks/slurm-nodes.yml --limit gpu03
    - mgmt01: sudo scontrol update nodename=gpu03 state=resume
    - mgmt01: sinfo
- Fault active: One node has a different MUNGE key
  - Symptom. sinfo shows gpu03 as down* while the other three are idle. slurmd is running on gpu03.
  - Diagnose
    - mgmt01: sinfo
    - mgmt01: scontrol show node gpu03 | grep -E "State|Reason"
    - mgmt01: cd ~/server-infrastructure
    - mgmt01: ansible -i inventories/production.ini gpu03 -b -m ansible.builtin.shell -a "journalctl -u slurmd | grep -i munge"
  - How to read it. "Munge decode failed: Invalid credential": gpu03 cannot authenticate messages from the controller. Its key differs from the one on mgmt01, as happens when a node is reinstalled and the key is regenerated instead of copied.
  - Fix. Copy the controller key again with the play, then tell Slurm the node may return to service. This cluster has ReturnToService=0, so a node that went down stays down until someone resumes it.
    - mgmt01: cd ~/server-infrastructure
    - mgmt01: ansible-playbook -i inventories/production.ini playbooks/slurm-nodes.yml --limit gpu03
    - mgmt01: sudo scontrol update nodename=gpu03 state=resume
    - mgmt01: sinfo

### 113. The silent fault: one port without flow control
- Nothing is down. Slow training
- Follow numbers
  - Job rate: the job log
  - Fabric screen: one amber link
  - Queue drops: that port
  - PFC table
  - Port setting

### 114. Lab: find the port from the numbers
- Step F.6
  - Start the four-node job and note its rate.
  - Remove PFC from port 1/26, as a mistake would.
  - Read the rate again: lower.
  - On the switch: find drops in the queue of class 3, find the port whose PFC is not operating.
  - Restore the setting, check the rate, cancel the job.
- sbatch in the simlator is pending. 

### 115. Your turn, eight tickets

### 116. Lab: one ticket, worked through

### 117. Where to go next

### 118. Section 10 recap: day two, incidents and tickets

### Quiz 10: Section 10 quiz: day two, incidents and tickets

