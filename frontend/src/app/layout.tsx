import type { Metadata } from "next";
import "./globals.css";
import Sidebar from "@/components/layout/Sidebar";

export const metadata: Metadata = {
  title: "MLLab — Interactive ML Playground",
  description: "See how machine learning learns. Explore algorithms, watch training in real time, and understand every mathematical step.",
  keywords: ["machine learning", "gradient descent", "linear regression", "interactive", "educational"],
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>
        <div style={{ display: "flex", minHeight: "100dvh" }}>
          <Sidebar />
          <main style={{ flex: 1, overflow: "auto" }}>
            {children}
          </main>
        </div>
      </body>
    </html>
  );
}
