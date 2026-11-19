import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  async rewrites() {
    return [
      {
        // Browser → Next.js dev server (:3000/api/*)
        //           → FastAPI backend  (:8000/api/*)
        // Fix 1: all frontend code uses clean relative /api/* URLs
        source:      "/api/:path*",
        destination: `${process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8000"}/api/:path*`,
      },
    ];
  },
};

export default nextConfig;
