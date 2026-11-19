"use client";
import { useState, useEffect, useRef, useCallback } from "react";
import type { TrainingStep } from "@/types";

export interface UseReplayReturn {
  currentStep: number;
  playing: boolean;
  speed: number;
  /** The current step object. Cast to TrainingStep or DTStep as needed. */
  currentState: unknown;
  setCurrentStep: (n: number) => void;
  setPlaying: (v: boolean) => void;
  setSpeed: (v: number) => void;
  goFirst: () => void;
  goPrev: () => void;
  goNext: () => void;
  goLast: () => void;
}

const SPEED_INTERVALS: Record<number, number> = {
  0.25: 800,
  0.5:  400,
  1:    200,
  2:    100,
  4:     50,
};

export function useReplay(steps: unknown[]): UseReplayReturn {
  const [currentStep, setCurrentStep] = useState(0);
  const [playing, setPlaying]         = useState(false);
  const [speed, setSpeed]             = useState(1);
  const intervalRef                   = useRef<ReturnType<typeof setInterval> | null>(null);

  const total = steps.length;
  const prevTotalRef = useRef(0);

  // Auto-advance when playing
  useEffect(() => {
    if (!playing || total === 0) return;
    intervalRef.current = setInterval(() => {
      setCurrentStep((prev) => {
        if (prev >= total - 1) {
          setPlaying(false);
          return prev;
        }
        return prev + 1;
      });
    }, SPEED_INTERVALS[speed] ?? 200);

    return () => {
      if (intervalRef.current) clearInterval(intervalRef.current);
    };
  }, [playing, speed, total]);

  // Track steps: follow live stream when training, reset on new run
  useEffect(() => {
    if (total === 0) {
      setCurrentStep(0);
      setPlaying(false);
    } else if (total > prevTotalRef.current && !playing) {
      setCurrentStep(total - 1);
    }
    prevTotalRef.current = total;
  }, [steps, total, playing]);

  const goFirst  = useCallback(() => { setPlaying(false); setCurrentStep(0); }, []);
  const goPrev   = useCallback(() => { setPlaying(false); setCurrentStep((p) => Math.max(0, p - 1)); }, []);
  const goNext   = useCallback(() => { setPlaying(false); setCurrentStep((p) => Math.min(total - 1, p + 1)); }, [total]);
  const goLast   = useCallback(() => { setPlaying(false); setCurrentStep(Math.max(0, total - 1)); }, [total]);

  const currentState = total > 0 ? steps[currentStep] ?? null : null;

  return { currentStep, playing, speed, currentState,
           setCurrentStep, setPlaying, setSpeed,
           goFirst, goPrev, goNext, goLast };
}

// Re-export TrainingStep for convenience so MathPanel can still import it
export type { TrainingStep };
