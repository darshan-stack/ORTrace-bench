import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // Static export: client-side only, no server, no upload.
  output: "export",
  images: { unoptimized: true },
};

export default nextConfig;
