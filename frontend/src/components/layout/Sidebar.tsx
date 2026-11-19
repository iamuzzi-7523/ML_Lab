"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";

const NAV = [
  { href: "/",            icon: "⬡",  label: "Home"        },
  { href: "/datasets",    icon: "⊞",  label: "Dataset Lab" },
  { href: "/playground",  icon: "⚗",  label: "Playground"  },
  { href: "/algorithms",  icon: "◈",  label: "Algorithms"  },
  { href: "/experiments", icon: "⊟",  label: "Experiments" },
];

export default function Sidebar() {
  const pathname = usePathname();

  return (
    <aside style={{
      width: 220,
      minHeight: "100dvh",
      background: "var(--color-surface-1)",
      borderRight: "1px solid var(--color-border)",
      display: "flex",
      flexDirection: "column",
      padding: "0 12px 24px",
      position: "sticky",
      top: 0,
      height: "100dvh",
    }}>
      {/* Logo */}
      <div style={{ padding: "22px 14px 20px" }}>
        <div style={{
          display: "flex", alignItems: "center", gap: 10,
          fontSize: "1.1rem", fontWeight: 700,
          color: "var(--color-text-primary)",
        }}>
          <span style={{
            fontSize: "1.4rem",
            background: "linear-gradient(135deg, var(--color-brand-400), #a78bfa)",
            WebkitBackgroundClip: "text",
            WebkitTextFillColor: "transparent",
          }}>⬡</span>
          <span>MLLab</span>
        </div>
        <div style={{ fontSize: "0.7rem", color: "var(--color-text-muted)", marginTop: 2, paddingLeft: 2 }}>
          Interactive ML Playground
        </div>
      </div>

      <div className="divider" style={{ margin: "0 2px 12px" }} />

      {/* Navigation */}
      <nav style={{ display: "flex", flexDirection: "column", gap: 2 }}>
        <div className="section-heading">Navigation</div>
        {NAV.map(({ href, icon, label }) => {
          const active = href === "/" ? pathname === "/" : pathname.startsWith(href);
          return (
            <Link
              key={href}
              href={href}
              className={`nav-link${active ? " active" : ""}`}
            >
              <span style={{ fontSize: "1rem", opacity: 0.85 }}>{icon}</span>
              {label}
            </Link>
          );
        })}
      </nav>

      {/* Bottom badge */}
      <div style={{ marginTop: "auto", padding: "0 14px" }}>
        <div style={{
          fontSize: "0.68rem",
          color: "var(--color-text-muted)",
          lineHeight: 1.5,
        }}>
          <span className="badge badge-blue" style={{ marginBottom: 6 }}>Full Suite</span><br />
          Regression &amp; Classification
        </div>
      </div>
    </aside>
  );
}
