/**
 * Hooks for credit and payment functionality.
 */

import { useState, useCallback, useEffect, useRef } from 'react';
import { apiClient as axiosClient } from '../api/axios';
import { useAuthStore } from '../stores/authStore';

// Types for credits API
export interface CreditBalance {
  balance_usd: number;
  reserved_usd: number;
  available_balance: number;
}

export interface Transaction {
  id: number;
  amount_usd: number;
  transaction_type: 'credit_purchase' | 'training_charge' | 'training_refund' | 'admin_adjustment' | 'inference_charge' | 'inference_refund' | 'patching_charge' | 'analysis_charge' | 'sae_charge' | 'probe_charge' | 'geometry_charge' | 'geometry_refund' | 'autointerp_charge' | 'autointerp_refund' | 'circuit_charge' | 'circuit_refund' | 'assistant' | 'storage_charge' | 'storage_refund';
  description: string | null;
  stripe_payment_intent_id: string | null;
  training_job_id: string | null;
  created_at: string;
}

export interface TransactionListResponse {
  transactions: Transaction[];
  /** How many transactions of the requested kind there are */
  total: number;
  /** Credits purchased or granted, over every transaction */
  added_usd: number;
  /** Charges less their refunds, over every transaction */
  used_usd: number;
}

/** added: purchases and credits granted; usage: charges and the refunds that settle them */
export type TransactionKind = 'all' | 'added' | 'usage';

export interface GPUPricing {
  gpu_type: string;
  display_name: string;
  rate_per_hour: number;
  description: string;
}

export interface PricingResponse {
  gpu_pricing: GPUPricing[];
  min_purchase: number;
  max_purchase: number;
  /** The fee on a custom model's upload: per GB (10^9 bytes), up to the cent, at least the minimum */
  upload_price_per_gb?: number;
  upload_min_fee?: number;
  /** What uploading an SAE costs */
  sae_upload_charge?: number;
}

/** What uploading a custom model's file of this size costs, as the backend charges it (null until the prices are known). */
export function uploadFee(bytes: number, pricing: PricingResponse | null): number | null {
  if (pricing?.upload_price_per_gb == null || pricing.upload_min_fee == null) return null;
  const cents = Math.ceil(Number(((bytes / 1e9) * pricing.upload_price_per_gb * 100).toFixed(6)));
  return Math.max(pricing.upload_min_fee, cents / 100);
}

export interface PaymentIntentResponse {
  client_secret: string;
  payment_intent_id: string;
  amount_usd: number;
  credits_usd: number;
}

/**
 * Hook for managing credit balance.
 */
export function useCreditBalance() {
  const [balance, setBalance] = useState<CreditBalance | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const { isAuthenticated, refreshUser } = useAuthStore();

  const fetchBalance = useCallback(async () => {
    if (!isAuthenticated) {
      setBalance(null);
      return;
    }

    setLoading(true);
    setError(null);
    try {
      const response = await axiosClient.get<CreditBalance>('/credits/balance');
      setBalance(response.data);
    } catch (err: any) {
      setError(err.response?.data?.detail || 'Failed to fetch balance');
    } finally {
      setLoading(false);
    }
  }, [isAuthenticated]);

  useEffect(() => {
    if (isAuthenticated) {
      fetchBalance();
    }
  }, [isAuthenticated, fetchBalance]);

  return {
    balance,
    loading,
    error,
    fetchBalance,
    refreshBalance: async () => {
      await fetchBalance();
      await refreshUser(); // Also refresh user data in auth store
    },
  };
}

const TRANSACTIONS_PAGE = 50;

/**
 * The user's transactions of one kind, newest first, a page at a time. Loads the first page when
 * the kind (or `refresh`) changes; `loadMore` appends the next.
 */
export function useTransactions(kind: TransactionKind, refresh?: unknown) {
  // `next` is where the next page starts: rows that arrive meanwhile shift the list down, so it can
  // run ahead of the rows shown (a later page repeats some, which are dropped)
  const [data, setData] = useState<(TransactionListResponse & { next: number }) | null>(null);
  // What's loading: the first page (the rows shown are stale until it comes) or the next one
  const [loading, setLoading] = useState<'first' | 'more' | null>(null);
  const [error, setError] = useState<string | null>(null);
  const { isAuthenticated } = useAuthStore();
  // Only the latest request's answer is shown (the kind can change while a page loads)
  const latest = useRef(0);

  const load = useCallback(async (offset: number) => {
    const request = ++latest.current;
    setLoading(offset === 0 ? 'first' : 'more');
    setError(null);
    try {
      const response = await axiosClient.get<TransactionListResponse>('/credits/transactions', {
        params: { kind, limit: TRANSACTIONS_PAGE, offset },
      });
      if (request !== latest.current) return;
      const next = offset + response.data.transactions.length;
      setData((prev) => {
        if (offset === 0 || !prev) return { ...response.data, next };
        const seen = new Set(prev.transactions.map((t) => t.id));
        return { ...response.data, next, transactions: [...prev.transactions, ...response.data.transactions.filter((t) => !seen.has(t.id))] };
      });
    } catch (err: any) {
      if (request !== latest.current) return;
      // A first page that didn't come leaves nothing of this kind to show (the rows are another kind's)
      if (offset === 0) setData(null);
      setError(err.response?.data?.detail || 'Couldn’t load transactions');
    } finally {
      if (request === latest.current) setLoading(null);
    }
  }, [kind]);

  useEffect(() => {
    if (isAuthenticated) load(0);
  }, [isAuthenticated, load, refresh]);

  return {
    transactions: data?.transactions ?? [],
    total: data?.total ?? 0,
    addedUsd: data?.added_usd ?? 0,
    usedUsd: data?.used_usd ?? 0,
    loaded: data !== null,
    loading,
    error,
    hasMore: data !== null && data.next < data.total,
    loadMore: () => load(data?.next ?? 0),
    reload: () => load(0),
  };
}

/**
 * Hook for pricing information.
 */
export function usePricing() {
  const [pricing, setPricing] = useState<PricingResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const fetchPricing = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const response = await axiosClient.get<PricingResponse>('/credits/pricing');
      setPricing(response.data);
    } catch (err: any) {
      setError(err.response?.data?.detail || 'Failed to fetch pricing');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchPricing();
  }, [fetchPricing]);

  return {
    pricing,
    gpuPricing: pricing?.gpu_pricing || [],
    minPurchase: pricing?.min_purchase || 5,
    maxPurchase: pricing?.max_purchase || 500,
    loading,
    error,
    fetchPricing,
  };
}

/**
 * Hook for payment operations.
 */
export function usePayment() {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const { refreshUser } = useAuthStore();

  const createPaymentIntent = useCallback(async (amountUsd: number): Promise<PaymentIntentResponse> => {
    setLoading(true);
    setError(null);
    try {
      const response = await axiosClient.post<PaymentIntentResponse>('/payments/create-intent', {
        amount_usd: amountUsd,
      });
      return response.data;
    } catch (err: any) {
      const message = err.response?.data?.detail || 'Failed to create payment';
      setError(message);
      throw new Error(message);
    } finally {
      setLoading(false);
    }
  }, []);

  const confirmPayment = useCallback(async (paymentIntentId: string) => {
    // Call backend to confirm payment and add credits, so the balance updates without waiting
    // for the Stripe webhook (and works without webhooks locally). The backend credits each
    // payment once, whichever of this call and the webhook arrives first.
    try {
      const response = await axiosClient.post(`/payments/confirm/${paymentIntentId}`);
      return response.data;
    } catch (err: any) {
      console.error('Failed to confirm payment:', err);
      // Don't throw - the payment succeeded, credits will be added via webhook in production
    }
  }, []);

  const onPaymentSuccess = useCallback(async (paymentIntentId?: string) => {
    // Confirm payment via backend (adds credits without webhook)
    if (paymentIntentId) {
      await confirmPayment(paymentIntentId);
    }
    // Refresh user data to update balance
    await refreshUser();
  }, [refreshUser, confirmPayment]);

  return {
    createPaymentIntent,
    confirmPayment,
    onPaymentSuccess,
    loading,
    error,
    clearError: () => setError(null),
  };
}

/**
 * Hook for Stripe configuration.
 */
export function useStripeConfig() {
  const [publishableKey, setPublishableKey] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const fetchConfig = async () => {
      try {
        const response = await axiosClient.get<{ publishable_key: string }>('/payments/config');
        setPublishableKey(response.data.publishable_key);
      } catch (err: any) {
        setError(err.response?.data?.detail || 'Failed to fetch Stripe config');
      } finally {
        setLoading(false);
      }
    };

    fetchConfig();
  }, []);

  return {
    publishableKey,
    loading,
    error,
    isConfigured: !!publishableKey,
  };
}
