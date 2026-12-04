//! Modular Rux `std` shard: `net_time` (`net::{TcpListener, TcpStream, UdpSocket,
//! SocketAddr, Ipv4Addr, ToSocketAddrs}`, `time::{Duration, Instant, SystemTime, UNIX_EPOCH}`).

#[cfg(windows)]
#[link(name = "ws2_32")]
extern "system" {
    fn WSAStartup(w_version_requested: u16, lp_wsa_data: *mut u8) -> i32;
    fn socket(af: i32, sock_type: i32, protocol: i32) -> usize;
    fn bind(s: usize, name: *const u8, namelen: i32) -> i32;
    fn listen(s: usize, backlog: i32) -> i32;
    fn accept(s: usize, addr: *mut u8, addrlen: *mut i32) -> usize;
    fn connect(s: usize, name: *const u8, namelen: i32) -> i32;
    fn send(s: usize, buf: *const u8, len: i32, flags: i32) -> i32;
    fn recv(s: usize, buf: *mut u8, len: i32, flags: i32) -> i32;
    fn sendto(
        s: usize,
        buf: *const u8,
        len: i32,
        flags: i32,
        to: *const u8,
        tolen: i32,
    ) -> i32;
    fn recvfrom(
        s: usize,
        buf: *mut u8,
        len: i32,
        flags: i32,
        from: *mut u8,
        fromlen: *mut i32,
    ) -> i32;
    fn setsockopt(
        s: usize,
        level: i32,
        optname: i32,
        optval: *const u8,
        optlen: i32,
    ) -> i32;
    fn getsockname(s: usize, name: *mut u8, namelen: *mut i32) -> i32;
    fn shutdown(s: usize, how: i32) -> i32;
    fn closesocket(s: usize) -> i32;
    fn getaddrinfo(
        node: *const u8,
        service: *const u8,
        hints: *const u8,
        res: *mut *mut u8,
    ) -> i32;
    fn freeaddrinfo(res: *mut u8);
}

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn QueryPerformanceCounter(lp_performance_count: *mut i64) -> i32;
    fn QueryPerformanceFrequency(lp_frequency: *mut i64) -> i32;
    fn GetSystemTimeAsFileTime(lp_system_time_as_file_time: *mut u64);
}

#[cfg(unix)]
#[link(name = "c")]
extern "C" {
    fn socket(domain: i32, sock_type: i32, protocol: i32) -> i32;
    fn bind(sockfd: i32, addr: *const u8, addrlen: u32) -> i32;
    fn listen(sockfd: i32, backlog: i32) -> i32;
    fn accept(sockfd: i32, addr: *mut u8, addrlen: *mut u32) -> i32;
    fn connect(sockfd: i32, addr: *const u8, addrlen: u32) -> i32;
    fn send(sockfd: i32, buf: *const u8, len: usize, flags: i32) -> isize;
    fn recv(sockfd: i32, buf: *mut u8, len: usize, flags: i32) -> isize;
    fn sendto(
        sockfd: i32,
        buf: *const u8,
        len: usize,
        flags: i32,
        dest_addr: *const u8,
        addrlen: u32,
    ) -> isize;
    fn recvfrom(
        sockfd: i32,
        buf: *mut u8,
        len: usize,
        flags: i32,
        src_addr: *mut u8,
        addrlen: *mut u32,
    ) -> isize;
    fn setsockopt(
        sockfd: i32,
        level: i32,
        optname: i32,
        optval: *const u8,
        optlen: u32,
    ) -> i32;
    fn getsockname(sockfd: i32, addr: *mut u8, addrlen: *mut u32) -> i32;
    fn shutdown(sockfd: i32, how: i32) -> i32;
    fn close(fd: i32) -> i32;
    fn getaddrinfo(
        node: *const u8,
        service: *const u8,
        hints: *const u8,
        res: *mut *mut u8,
    ) -> i32;
    fn freeaddrinfo(res: *mut u8);
    fn clock_gettime(clk_id: i32, tp: *mut u64) -> i32;
}

pub mod std {
    pub mod net {
        #[derive(Copy, Clone)]
        pub struct Ipv4Addr {
            pub a: u8,
            pub b: u8,
            pub c: u8,
            pub d: u8,
        }

        impl Ipv4Addr {
            #[inline]
            pub fn new(a: u8, b: u8, c: u8, d: u8) -> Ipv4Addr {
                Ipv4Addr { a, b, c, d }
            }

            #[inline]
            pub fn localhost() -> Ipv4Addr {
                Ipv4Addr {
                    a: 127u8,
                    b: 0u8,
                    c: 0u8,
                    d: 1u8,
                }
            }

            #[inline]
            pub fn unspecified() -> Ipv4Addr {
                Ipv4Addr {
                    a: 0u8,
                    b: 0u8,
                    c: 0u8,
                    d: 0u8,
                }
            }
        }

        #[derive(Copy, Clone)]
        pub struct SocketAddr {
            pub ip: Ipv4Addr,
            pub port: u16,
        }

        impl SocketAddr {
            #[inline]
            pub fn new(ip: Ipv4Addr, port: u16) -> SocketAddr {
                SocketAddr { ip, port }
            }

            #[inline]
            pub fn ip(&self) -> Ipv4Addr {
                self.ip
            }

            #[inline]
            pub fn port(&self) -> u16 {
                self.port
            }
        }

        pub trait ToSocketAddrs {
            fn to_socket_addrs(&self) -> Result<SocketAddr, i32>;
        }

        impl ToSocketAddrs for SocketAddr {
            #[inline]
            fn to_socket_addrs(&self) -> Result<SocketAddr, i32> {
                Ok(*self)
            }
        }

        pub struct TcpStream {
            pub fd: usize,
        }

        pub struct TcpListener {
            pub fd: usize,
        }

        pub struct Incoming {
            pub fd: usize,
        }

        fn parse_ipv4_port_str(s: &str) -> Result<SocketAddr, i32> {
            let bytes = s.as_bytes();
            let mut octets: [u8; 4] = [0u8; 4];
            let mut oi: usize = 0usize;
            let mut acc: u32 = 0u32;
            let mut has_digit: bool = false;
            let mut i: usize = 0usize;
            let n: usize = bytes.len();
            while i < n {
                let b: u8 = bytes[i];
                if b >= 48u8 && b <= 57u8 {
                    acc = acc * 10u32 + ((b - 48u8) as u32);
                    if acc > 65535u32 {
                        return Err(-1);
                    }
                    has_digit = true;
                } else if b == 46u8 {
                    if !has_digit || oi >= 3usize || acc > 255u32 {
                        return Err(-1);
                    }
                    octets[oi] = acc as u8;
                    oi += 1usize;
                    acc = 0u32;
                    has_digit = false;
                } else if b == 58u8 {
                    if !has_digit || oi != 3usize || acc > 255u32 {
                        return Err(-1);
                    }
                    octets[3] = acc as u8;
                    oi = 4usize;
                    acc = 0u32;
                    has_digit = false;
                } else {
                    return Err(-1);
                }
                i += 1usize;
            }
            if oi != 4usize || !has_digit || acc > 65535u32 {
                return Err(-1);
            }
            Ok(SocketAddr {
                ip: Ipv4Addr {
                    a: octets[0],
                    b: octets[1],
                    c: octets[2],
                    d: octets[3],
                },
                port: acc as u16,
            })
        }

        pub struct UdpSocket {
            pub fd: usize,
        }

        #[cfg(windows)]
        fn ensure_wsa() {
            let mut wsa: [u8; 408] = [0u8; 408];
            unsafe {
                WSAStartup(0x0202u16, wsa.as_mut_ptr());
            }
        }

        #[cfg(unix)]
        fn ensure_wsa() {}

        fn encode_sockaddr_in(addr: SocketAddr, out: &mut [u8; 16]) {
            out[0] = 2u8;
            out[1] = 0u8;
            out[2] = ((addr.port >> 8u16) & 0xFFu16) as u8;
            out[3] = (addr.port & 0xFFu16) as u8;
            out[4] = addr.ip.a;
            out[5] = addr.ip.b;
            out[6] = addr.ip.c;
            out[7] = addr.ip.d;
        }

        fn decode_sockaddr_in(raw: &[u8; 16]) -> SocketAddr {
            let port: u16 = ((raw[2] as u16) << 8u16) | (raw[3] as u16);
            SocketAddr {
                ip: Ipv4Addr {
                    a: raw[4],
                    b: raw[5],
                    c: raw[6],
                    d: raw[7],
                },
                port,
            }
        }

        impl TcpStream {
            #[cfg(windows)]
            pub fn connect(addr: SocketAddr) -> Result<TcpStream, i32> {
                ensure_wsa();
                let s: usize = unsafe { socket(2, 1, 6) };
                if s == 0xFFFFFFFFFFFFFFFFusize {
                    return Err(-1);
                }
                let mut sa: [u8; 16] = [0u8; 16];
                encode_sockaddr_in(addr, &mut sa);
                let rc: i32 = unsafe { connect(s, sa.as_ptr(), 16) };
                if rc != 0 {
                    unsafe {
                        closesocket(s);
                    }
                    return Err(-1);
                }
                Ok(TcpStream { fd: s })
            }

            #[cfg(unix)]
            pub fn connect(addr: SocketAddr) -> Result<TcpStream, i32> {
                ensure_wsa();
                let s: i32 = unsafe { socket(2, 1, 6) };
                if s < 0 {
                    return Err(-1);
                }
                let mut sa: [u8; 16] = [0u8; 16];
                encode_sockaddr_in(addr, &mut sa);
                let rc: i32 = unsafe { connect(s, sa.as_ptr(), 16u32) };
                if rc != 0 {
                    unsafe {
                        close(s);
                    }
                    return Err(-1);
                }
                Ok(TcpStream { fd: s as usize })
            }

            pub fn connect_str(addr: &str) -> Result<TcpStream, i32> {
                let sa: SocketAddr = parse_ipv4_port_str(addr)?;
                TcpStream::connect(sa)
            }

            #[cfg(windows)]
            pub fn write_raw(&mut self, buf: *const u8, len: usize) -> Result<usize, i32> {
                let n: i32 = unsafe { send(self.fd, buf, len as i32, 0) };
                if n < 0 {
                    return Err(-1);
                }
                Ok(n as usize)
            }

            #[cfg(unix)]
            pub fn write_raw(&mut self, buf: *const u8, len: usize) -> Result<usize, i32> {
                let n: isize = unsafe { send(self.fd as i32, buf, len, 0) };
                if n < 0isize {
                    return Err(-1);
                }
                Ok(n as usize)
            }

            #[cfg(windows)]
            pub fn read_raw(&mut self, buf: *mut u8, cap: usize) -> Result<usize, i32> {
                let n: i32 = unsafe { recv(self.fd, buf, cap as i32, 0) };
                if n < 0 {
                    return Err(-1);
                }
                Ok(n as usize)
            }

            #[cfg(unix)]
            pub fn read_raw(&mut self, buf: *mut u8, cap: usize) -> Result<usize, i32> {
                let n: isize = unsafe { recv(self.fd as i32, buf, cap, 0) };
                if n < 0isize {
                    return Err(-1);
                }
                Ok(n as usize)
            }

            pub fn read(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
                self.read_raw(buf.as_ptr() as *mut u8, buf.len())
            }

            pub fn write(&mut self, buf: &[u8]) -> Result<usize, i32> {
                self.write_raw(buf.as_ptr(), buf.len())
            }

            pub fn write_all(&mut self, buf: &[u8]) -> Result<i32, i32> {
                let len: usize = buf.len();
                let mut sent: usize = 0usize;
                let ptr: *const u8 = buf.as_ptr();
                while sent < len {
                    let n: usize = unsafe { self.write_raw(ptr.byte_add(sent), len - sent)? };
                    if n == 0usize {
                        return Err(-1);
                    }
                    sent += n;
                }
                Ok(0)
            }

            pub fn read_exact(&mut self, buf: &mut [u8]) -> Result<i32, i32> {
                let len: usize = buf.len();
                let mut got: usize = 0usize;
                let ptr: *mut u8 = buf.as_ptr() as *mut u8;
                while got < len {
                    let n: usize = unsafe { self.read_raw(ptr.byte_add(got), len - got)? };
                    if n == 0usize {
                        return Err(-1);
                    }
                    got += n;
                }
                Ok(0)
            }

            #[cfg(windows)]
            pub fn shutdown(&self, how: i32) -> Result<i32, i32> {
                if unsafe { shutdown(self.fd, how) } != 0 {
                    return Err(-1);
                }
                Ok(0)
            }

            #[cfg(unix)]
            pub fn shutdown(&self, how: i32) -> Result<i32, i32> {
                if unsafe { shutdown(self.fd as i32, how) } != 0 {
                    return Err(-1);
                }
                Ok(0)
            }

            #[cfg(windows)]
            pub fn local_addr(&self) -> Result<SocketAddr, i32> {
                let mut sa: [u8; 16] = [0u8; 16];
                let mut slen: i32 = 16;
                if unsafe { getsockname(self.fd, sa.as_mut_ptr(), &mut slen as *mut i32) } != 0 {
                    return Err(-1);
                }
                Ok(decode_sockaddr_in(&sa))
            }

            #[cfg(unix)]
            pub fn local_addr(&self) -> Result<SocketAddr, i32> {
                let mut sa: [u8; 16] = [0u8; 16];
                let mut slen: u32 = 16u32;
                if unsafe { getsockname(self.fd as i32, sa.as_mut_ptr(), &mut slen as *mut u32) } != 0 {
                    return Err(-1);
                }
                Ok(decode_sockaddr_in(&sa))
            }
        }

        impl Drop for TcpStream {
            #[cfg(windows)]
            fn drop(&mut self) {
                if self.fd != 0xFFFFFFFFFFFFFFFFusize {
                    unsafe {
                        closesocket(self.fd);
                    }
                }
            }

            #[cfg(unix)]
            fn drop(&mut self) {
                if self.fd != 0xFFFFFFFFFFFFFFFFusize {
                    unsafe {
                        close(self.fd as i32);
                    }
                }
            }
        }

        impl TcpListener {
            pub fn bind_str(addr: &str) -> Result<TcpListener, i32> {
                let sa: SocketAddr = parse_ipv4_port_str(addr)?;
                TcpListener::bind(sa)
            }

            #[cfg(windows)]
            pub fn bind(addr: SocketAddr) -> Result<TcpListener, i32> {
                ensure_wsa();
                let s: usize = unsafe { socket(2, 1, 6) };
                if s == 0xFFFFFFFFFFFFFFFFusize {
                    return Err(-1);
                }
                let mut sa: [u8; 16] = [0u8; 16];
                encode_sockaddr_in(addr, &mut sa);
                if unsafe { bind(s, sa.as_ptr(), 16) } != 0 {
                    unsafe {
                        closesocket(s);
                    }
                    return Err(-1);
                }
                if unsafe { listen(s, 128) } != 0 {
                    unsafe {
                        closesocket(s);
                    }
                    return Err(-1);
                }
                Ok(TcpListener { fd: s })
            }

            #[cfg(unix)]
            pub fn bind(addr: SocketAddr) -> Result<TcpListener, i32> {
                ensure_wsa();
                let s: i32 = unsafe { socket(2, 1, 6) };
                if s < 0 {
                    return Err(-1);
                }
                let mut sa: [u8; 16] = [0u8; 16];
                encode_sockaddr_in(addr, &mut sa);
                if unsafe { bind(s, sa.as_ptr(), 16u32) } != 0 {
                    unsafe {
                        close(s);
                    }
                    return Err(-1);
                }
                if unsafe { listen(s, 128) } != 0 {
                    unsafe {
                        close(s);
                    }
                    return Err(-1);
                }
                Ok(TcpListener { fd: s as usize })
            }

            #[cfg(windows)]
            fn accept_fd(fd: usize) -> Result<TcpStream, i32> {
                let mut sa: [u8; 16] = [0u8; 16];
                let mut slen: i32 = 16;
                let client: usize =
                    unsafe { accept(fd, sa.as_mut_ptr(), &mut slen as *mut i32) };
                if client == 0xFFFFFFFFFFFFFFFFusize {
                    return Err(-1);
                }
                Ok(TcpStream { fd: client })
            }

            #[cfg(unix)]
            fn accept_fd(fd: usize) -> Result<TcpStream, i32> {
                let mut sa: [u8; 16] = [0u8; 16];
                let mut slen: u32 = 16u32;
                let client: i32 =
                    unsafe { accept(fd as i32, sa.as_mut_ptr(), &mut slen as *mut u32) };
                if client < 0 {
                    return Err(-1);
                }
                Ok(TcpStream {
                    fd: client as usize,
                })
            }

            pub fn accept(&self) -> Result<TcpStream, i32> {
                TcpListener::accept_fd(self.fd)
            }

            #[cfg(windows)]
            pub fn local_addr(&self) -> Result<SocketAddr, i32> {
                let mut sa: [u8; 16] = [0u8; 16];
                let mut slen: i32 = 16;
                if unsafe { getsockname(self.fd, sa.as_mut_ptr(), &mut slen as *mut i32) } != 0 {
                    return Err(-1);
                }
                Ok(decode_sockaddr_in(&sa))
            }

            #[cfg(unix)]
            pub fn local_addr(&self) -> Result<SocketAddr, i32> {
                let mut sa: [u8; 16] = [0u8; 16];
                let mut slen: u32 = 16u32;
                if unsafe { getsockname(self.fd as i32, sa.as_mut_ptr(), &mut slen as *mut u32) }
                    != 0
                {
                    return Err(-1);
                }
                Ok(decode_sockaddr_in(&sa))
            }

            pub fn incoming(&self) -> Incoming {
                Incoming { fd: self.fd }
            }
        }

        impl Incoming {
            pub fn next(&mut self) -> Option<Result<TcpStream, i32>> {
                Some(TcpListener::accept_fd(self.fd))
            }
        }

        impl Drop for TcpListener {
            #[cfg(windows)]
            fn drop(&mut self) {
                if self.fd != 0xFFFFFFFFFFFFFFFFusize {
                    unsafe {
                        closesocket(self.fd);
                    }
                }
            }

            #[cfg(unix)]
            fn drop(&mut self) {
                if self.fd != 0xFFFFFFFFFFFFFFFFusize {
                    unsafe {
                        close(self.fd as i32);
                    }
                }
            }
        }

        impl UdpSocket {
            #[cfg(windows)]
            pub fn bind(addr: SocketAddr) -> Result<UdpSocket, i32> {
                ensure_wsa();
                let s: usize = unsafe { socket(2, 2, 17) };
                if s == 0xFFFFFFFFFFFFFFFFusize {
                    return Err(-1);
                }
                let mut sa: [u8; 16] = [0u8; 16];
                encode_sockaddr_in(addr, &mut sa);
                if unsafe { bind(s, sa.as_ptr(), 16) } != 0 {
                    unsafe {
                        closesocket(s);
                    }
                    return Err(-1);
                }
                Ok(UdpSocket { fd: s })
            }

            #[cfg(unix)]
            pub fn bind(addr: SocketAddr) -> Result<UdpSocket, i32> {
                ensure_wsa();
                let s: i32 = unsafe { socket(2, 2, 17) };
                if s < 0 {
                    return Err(-1);
                }
                let mut sa: [u8; 16] = [0u8; 16];
                encode_sockaddr_in(addr, &mut sa);
                if unsafe { bind(s, sa.as_ptr(), 16u32) } != 0 {
                    unsafe {
                        close(s);
                    }
                    return Err(-1);
                }
                Ok(UdpSocket { fd: s as usize })
            }

            #[cfg(windows)]
            pub fn local_addr(&self) -> Result<SocketAddr, i32> {
                let mut sa: [u8; 16] = [0u8; 16];
                let mut slen: i32 = 16;
                if unsafe { getsockname(self.fd, sa.as_mut_ptr(), &mut slen as *mut i32) } != 0 {
                    return Err(-1);
                }
                Ok(decode_sockaddr_in(&sa))
            }

            #[cfg(unix)]
            pub fn local_addr(&self) -> Result<SocketAddr, i32> {
                let mut sa: [u8; 16] = [0u8; 16];
                let mut slen: u32 = 16u32;
                if unsafe { getsockname(self.fd as i32, sa.as_mut_ptr(), &mut slen as *mut u32) } != 0 {
                    return Err(-1);
                }
                Ok(decode_sockaddr_in(&sa))
            }

            #[cfg(windows)]
            pub fn send_to(&self, buf: &[u8], addr: SocketAddr) -> Result<usize, i32> {
                let mut sa: [u8; 16] = [0u8; 16];
                encode_sockaddr_in(addr, &mut sa);
                let n: i32 = unsafe {
                    sendto(self.fd, buf.as_ptr(), buf.len() as i32, 0, sa.as_ptr(), 16)
                };
                if n < 0 {
                    return Err(-1);
                }
                Ok(n as usize)
            }

            #[cfg(unix)]
            pub fn send_to(&self, buf: &[u8], addr: SocketAddr) -> Result<usize, i32> {
                let mut sa: [u8; 16] = [0u8; 16];
                encode_sockaddr_in(addr, &mut sa);
                let n: isize = unsafe {
                    sendto(self.fd as i32, buf.as_ptr(), buf.len(), 0, sa.as_ptr(), 16u32)
                };
                if n < 0isize {
                    return Err(-1);
                }
                Ok(n as usize)
            }

            #[cfg(windows)]
            pub fn recv_from(&self, buf: &mut [u8]) -> Result<usize, i32> {
                let mut sa: [u8; 16] = [0u8; 16];
                let mut slen: i32 = 16;
                let n: i32 = unsafe {
                    recvfrom(
                        self.fd,
                        buf.as_ptr() as *mut u8,
                        buf.len() as i32,
                        0,
                        sa.as_mut_ptr(),
                        &mut slen as *mut i32,
                    )
                };
                if n < 0 {
                    return Err(-1);
                }
                Ok(n as usize)
            }

            #[cfg(unix)]
            pub fn recv_from(&self, buf: &mut [u8]) -> Result<usize, i32> {
                let mut sa: [u8; 16] = [0u8; 16];
                let mut slen: u32 = 16u32;
                let n: isize = unsafe {
                    recvfrom(
                        self.fd as i32,
                        buf.as_ptr() as *mut u8,
                        buf.len(),
                        0,
                        sa.as_mut_ptr(),
                        &mut slen as *mut u32,
                    )
                };
                if n < 0isize {
                    return Err(-1);
                }
                Ok(n as usize)
            }
        }

        impl Drop for UdpSocket {
            #[cfg(windows)]
            fn drop(&mut self) {
                if self.fd != 0xFFFFFFFFFFFFFFFFusize {
                    unsafe {
                        closesocket(self.fd);
                    }
                }
            }

            #[cfg(unix)]
            fn drop(&mut self) {
                if self.fd != 0xFFFFFFFFFFFFFFFFusize {
                    unsafe {
                        close(self.fd as i32);
                    }
                }
            }
        }
    }

    pub mod time {
        #[derive(Copy, Clone)]
        pub struct Duration {
            pub secs: u64,
            pub nanos: u32,
        }

        impl Duration {
            #[inline]
            pub fn new(secs: u64, nanos: u32) -> Duration {
                let extra: u64 = (nanos / 1000000000u32) as u64;
                let rem: u32 = nanos % 1000000000u32;
                Duration {
                    secs: secs + extra,
                    nanos: rem,
                }
            }

            #[inline]
            pub fn from_secs(secs: u64) -> Duration {
                Duration { secs, nanos: 0u32 }
            }

            #[inline]
            pub fn from_millis(millis: u64) -> Duration {
                Duration {
                    secs: millis / 1000u64,
                    nanos: ((millis % 1000u64) * 1000000u64) as u32,
                }
            }

            #[inline]
            pub fn from_micros(micros: u64) -> Duration {
                Duration {
                    secs: micros / 1000000u64,
                    nanos: ((micros % 1000000u64) * 1000u64) as u32,
                }
            }

            #[inline]
            pub fn from_nanos(nanos: u64) -> Duration {
                Duration {
                    secs: nanos / 1000000000u64,
                    nanos: (nanos % 1000000000u64) as u32,
                }
            }

            #[inline]
            pub fn as_secs(&self) -> u64 {
                self.secs
            }

            #[inline]
            pub fn as_millis(&self) -> u64 {
                self.secs * 1000u64 + (self.nanos as u64) / 1000000u64
            }

            #[inline]
            pub fn as_nanos(&self) -> u64 {
                self.secs * 1000000000u64 + (self.nanos as u64)
            }

            #[inline]
            pub fn as_secs_f64(&self) -> f64 {
                (self.secs as f64) + (self.nanos as f64) / 1000000000.0
            }

            #[inline]
            pub fn checked_add(self, rhs: Duration) -> Option<Duration> {
                let mut total_nanos: u32 = self.nanos + rhs.nanos;
                let mut carry: u64 = 0u64;
                if total_nanos >= 1000000000u32 {
                    total_nanos -= 1000000000u32;
                    carry = 1u64;
                }
                Some(Duration {
                    secs: self.secs + rhs.secs + carry,
                    nanos: total_nanos,
                })
            }

            #[inline]
            pub fn saturating_sub(self, rhs: Duration) -> Duration {
                if self.secs < rhs.secs || (self.secs == rhs.secs && self.nanos <= rhs.nanos) {
                    return Duration {
                        secs: 0u64,
                        nanos: 0u32,
                    };
                }
                if self.nanos >= rhs.nanos {
                    Duration {
                        secs: self.secs - rhs.secs,
                        nanos: self.nanos - rhs.nanos,
                    }
                } else {
                    Duration {
                        secs: self.secs - rhs.secs - 1u64,
                        nanos: self.nanos + 1000000000u32 - rhs.nanos,
                    }
                }
            }
        }

        #[derive(Copy, Clone)]
        pub struct Instant {
            pub secs: u64,
            pub nanos: u32,
        }

        impl Instant {
            #[cfg(windows)]
            pub fn now() -> Instant {
                let mut cnt: i64 = 0i64;
                let mut freq: i64 = 1i64;
                unsafe {
                    QueryPerformanceCounter(&mut cnt as *mut i64);
                    QueryPerformanceFrequency(&mut freq as *mut i64);
                }
                let f: u64 = if freq <= 0i64 { 1u64 } else { freq as u64 };
                let c: u64 = cnt as u64;
                let secs: u64 = c / f;
                let rem: u64 = ((c % f) * 1000000000u64) / f;
                Instant {
                    secs,
                    nanos: rem as u32,
                }
            }

            #[cfg(unix)]
            pub fn now() -> Instant {
                let mut tp: [u64; 2] = [0u64; 2];
                unsafe {
                    clock_gettime(1, tp.as_mut_ptr());
                }
                Instant {
                    secs: tp[0],
                    nanos: tp[1] as u32,
                }
            }

            #[inline]
            pub fn duration_since(&self, earlier: Instant) -> Duration {
                let cur: Duration = Duration {
                    secs: self.secs,
                    nanos: self.nanos,
                };
                let prev: Duration = Duration {
                    secs: earlier.secs,
                    nanos: earlier.nanos,
                };
                cur.saturating_sub(prev)
            }

            #[inline]
            pub fn elapsed(&self) -> Duration {
                Instant::now().duration_since(*self)
            }
        }

        #[derive(Copy, Clone)]
        pub struct SystemTime {
            pub secs: u64,
            pub nanos: u32,
        }

        pub const UNIX_EPOCH: SystemTime = SystemTime {
            secs: 0u64,
            nanos: 0u32,
        };

        impl SystemTime {
            #[cfg(windows)]
            pub fn now() -> SystemTime {
                let mut ft: u64 = 0u64;
                unsafe {
                    GetSystemTimeAsFileTime(&mut ft as *mut u64);
                }
                let diff_100ns: u64 = 116444736000000000u64;
                let unix_100ns: u64 = if ft > diff_100ns { ft - diff_100ns } else { 0u64 };
                SystemTime {
                    secs: unix_100ns / 10000000u64,
                    nanos: ((unix_100ns % 10000000u64) * 100u64) as u32,
                }
            }

            #[cfg(unix)]
            pub fn now() -> SystemTime {
                let mut tp: [u64; 2] = [0u64; 2];
                unsafe {
                    clock_gettime(0, tp.as_mut_ptr());
                }
                SystemTime {
                    secs: tp[0],
                    nanos: tp[1] as u32,
                }
            }

            #[inline]
            pub fn duration_since(&self, earlier: SystemTime) -> Result<Duration, i32> {
                if self.secs < earlier.secs
                    || (self.secs == earlier.secs && self.nanos < earlier.nanos)
                {
                    return Err(-1);
                }
                let cur: Duration = Duration {
                    secs: self.secs,
                    nanos: self.nanos,
                };
                let prev: Duration = Duration {
                    secs: earlier.secs,
                    nanos: earlier.nanos,
                };
                Ok(cur.saturating_sub(prev))
            }
        }
    }
}
