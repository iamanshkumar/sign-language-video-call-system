import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // The app is opened from a private LAN address (192.168.x.x, 10.x.x.x, or 172.x.x.x on
  // phone hotspots) during local two-device testing. Next otherwise blocks dev asset/HMR
  // requests from a hostname other than localhost.
  allowedDevOrigins: ["192.168.*.*", "10.*.*.*", "172.*.*.*"],
};

export default nextConfig;
