// Finite-system ATM. Only the forward neighbors of each site are stored.
#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <torch/library.h>
#include <algorithm>
#include <cmath>
#include <optional>
#include <vector>

namespace {
using at::Tensor;
struct Edge {
    int64_t to;
    double r2, p, dlogp, inv_sum;
    int64_t index;
    double dlog_beta;
};

// p = g / r^2. Factoring one more squared distance out of each edge
// makes the triangle polynomial division-free, including its derivatives.
Edge edge(int64_t j, double r2, double beta, double cutoff, double width,
          double response, double inv_sum, int64_t index) {
    const double r = std::sqrt(r2), u = beta * r;
    double term = std::exp(-u), sum = term;
    for (int k = 1; k <= 6; ++k) {
        term *= u / k;
        sum += term;
    }
    double damp = 1 - sum;
    if (u < 2) {
        // Directly sum the exponential tail to avoid catastrophic cancellation.
        double tail = term;
        damp = 0;
        for (int k = 7; k <= 32; ++k) {
            tail *= u / k;
            damp += tail;
        }
    }
    // The distance switch is independent of the TT exponent.
    const double log_u = u * term / damp;
    double slope = log_u - 5;
    const double t = (cutoff - r) / width;
    if (t < 1) {
        const double poly = 10 + t * (6 * t - 15);
        slope -= 30 * r * (1 - t) * (1 - t) / (width * t * poly);
        damp *= t * t * t * poly;
    }
    return {j, r2, response * inv_sum * damp / (r2 * r2 * r), slope / (2 * r2),
            inv_sum, index, log_u / beta};
}

// Store dE/dR, alpha*dE/dalpha, and dE/domega per site in thread-local rows.
inline void accumulate(double* grad, const double* xyz, int64_t i, int64_t j,
                       double twice_dEdR2, double energy, double dw) {
    double* a = grad + 5*i;
    double* b = grad + 5*j;
    for (int d = 0; d < 3; ++d) {
        const double v = twice_dEdR2 * (xyz[3*i+d] - xyz[3*j+d]);
        a[d] += v;
        b[d] -= v;
    }
    a[3] += energy;
    a[4] += dw;
}

using Rows = std::vector<std::vector<Edge>>;

template<bool derivatives, bool edge_grad = false>
void triangles(const Rows& rows, const double* xyz, const std::vector<double>& w,
               const int64_t* group, int64_t worker, int64_t workers,
               double* totals, double* grad, double* db = nullptr) {
    std::vector<const Edge*> lookup(rows.size(), nullptr);
    for (int64_t i = worker; i < static_cast<int64_t>(rows.size()); i += workers) {
        const auto& out = rows[i];
        if (out.size() < 2) continue;
        for (const auto& e : out) lookup[e.to] = &e;
        double subtotal = 0;
        for (const auto& a : out) {
            const auto j = a.to;
            for (const auto& b : rows[j]) {
                const auto k = b.to;
                const auto* c = lookup[k];
                if (!c) continue; // i < j < k and all three edges required
                const double x = a.r2, y = b.r2, z = c->r2;
                const double A = y + z - x, B = z + x - y, C = x + y - z;
                const double f = x*y*z + 0.375*A*B*C;
                const double pref = 1.5 * a.p * b.p * c->p;
                const double scale = pref * (w[i] + w[j] + w[k]);
                const double energy = scale * f;
                subtotal += energy;
                if constexpr (derivatives) {
                    if constexpr (edge_grad) {
                        db[a.index] += energy * a.dlog_beta;
                        db[b.index] += energy * b.dlog_beta;
                        db[c->index] += energy * c->dlog_beta;
                    }
                    const double ab = 0.375*A*B, ac = 0.375*A*C, bc = 0.375*B*C;
                    const double dx = y*z + ab + ac - bc + f*a.dlogp;
                    const double dy = z*x + ab + bc - ac + f*b.dlogp;
                    const double dz = x*y + ac + bc - ab + f*c->dlogp;
                    // The numerator's 1/w_i term is applied once after reduction.
                    accumulate(grad, xyz, i, j, 2*scale*dx, energy,
                               pref*f - energy*(a.inv_sum + c->inv_sum));
                    accumulate(grad, xyz, j, k, 2*scale*dy, energy,
                               pref*f - energy*(a.inv_sum + b.inv_sum));
                    accumulate(grad, xyz, k, i, 2*scale*dz, energy,
                               pref*f - energy*(b.inv_sum + c->inv_sum));
                }
            }
        }
        totals[group[i]] += subtotal;
        for (const auto& e : out) lookup[e.to] = nullptr;
    }
}

std::tuple<Tensor,Tensor,Tensor> compute(const Tensor& positions, const Tensor& alpha,
        const Tensor& eta, const Tensor& left, const Tensor& right, const Tensor& groups,
        int64_t count, double beta, double cutoff, double width, bool derivatives,
        const std::optional<Tensor>& edge_beta) {
    for (auto* t : {&positions, &alpha, &eta, &left, &right, &groups})
        TORCH_CHECK(t->is_cpu() && t->is_contiguous(), "expected contiguous CPU inputs");
    const auto n = positions.size(0);
    TORCH_CHECK(positions.dim()==2 && positions.size(1)==3 && alpha.numel()==n &&
                eta.numel()==n && groups.numel()==n && left.numel()==right.numel() &&
                count>=0 && beta>0 && width>0 && cutoff>width, "invalid ATM inputs");
    const auto* xyz = positions.const_data_ptr<double>();
    const auto* al = alpha.const_data_ptr<double>();
    const auto* et = eta.const_data_ptr<double>();
    const auto* ai = left.const_data_ptr<int64_t>();
    const auto* aj = right.const_data_ptr<int64_t>();
    const auto* group = groups.const_data_ptr<int64_t>();
    const double* exponents = nullptr;
    if (edge_beta) {
        TORCH_CHECK(edge_beta->is_cpu() && edge_beta->is_contiguous() &&
                    edge_beta->numel()==left.numel(), "invalid edge_beta");
        exponents = edge_beta->const_data_ptr<double>();
    }
    Rows rows(n);
    std::vector<double> w(n), aw(n);
    for (int64_t i = 0; i < n; ++i) {
        TORCH_CHECK(group[i]>=0 && group[i]<count && al[i]>0 && et[i]>0,
                    "invalid ATM site or group");
        w[i] = et[i] * (4.0/3);
        aw[i] = std::sqrt(al[i]*w[i]);
    }
    // FF5 supplies either all pairs or a neighbor list covering the switch.
    for (int64_t e = 0; e < left.numel(); ++e) {
        const auto i = std::min(ai[e],aj[e]), j = std::max(ai[e],aj[e]);
        TORCH_CHECK(i>=0 && j<n && i!=j && group[i]==group[j], "invalid ATM pair");
        double r2 = 0;
        for (int d = 0; d < 3; ++d) {
            const double delta = xyz[3*i+d] - xyz[3*j+d];
            r2 += delta * delta;
        }
        const double b = exponents ? exponents[e] : beta;
        TORCH_CHECK(b > 0 && std::isfinite(b), "expected a positive finite ATM exponent");
        if (r2 >= cutoff*cutoff || r2 == 0) continue;
        rows[i].push_back(edge(j,r2,b,cutoff,width,aw[i]*aw[j],1/(w[i]+w[j]),e));
    }
    std::vector<int64_t> seen(n,-1);
    for (int64_t i = 0; i < n; ++i)
        for (const auto& e : rows[i]) {
            TORCH_CHECK(seen[e.to]!=i, "duplicate ATM pair");
            seen[e.to] = i;
        }
    const auto workers = std::min<int64_t>(at::get_num_threads(), 1+n/16);
    auto energy = at::zeros({workers,count},positions.options());
    auto partial = at::zeros({workers,derivatives ? n : 0,5},positions.options());
    // The middle edge can appear in several workers' triangles.
    const auto ne = derivatives && exponents ? left.numel() : 0;
    auto db = at::zeros({workers,ne},positions.options());
    auto* db_data = db.data_ptr<double>();
    auto* values = energy.data_ptr<double>();
    auto* grads = partial.data_ptr<double>();
    at::parallel_for(0,workers,1,[&](int64_t start,int64_t end) {
        for (auto t = start; t < end; ++t) {
            if (ne)
                triangles<true,true>(rows,xyz,w,group,t,workers,values+t*count,grads+t*n*5,db_data+t*ne);
            else if (derivatives)
                triangles<true>(rows,xyz,w,group,t,workers,values+t*count,grads+t*n*5);
            else
                triangles<false>(rows,xyz,w,group,t,workers,values+t*count,nullptr);
        }
    });
    auto grad = partial.sum(0);
    if (derivatives) {
        auto* g = grad.data_ptr<double>();
        for (int64_t i = 0; i < n; ++i) {
            g[5*i+4] = (g[5*i+4] + g[5*i+3]/w[i]) * (4.0/3);
            g[5*i+3] /= al[i];
        }
    }
    return {energy.sum(0), grad, db.sum(0)};
}
} // namespace

TORCH_LIBRARY_FRAGMENT(qcmlforge, m) {
    m.def("sparse_atm(Tensor xyz, Tensor alpha, Tensor eta, Tensor left, Tensor right, "
          "Tensor groups, int count, float beta, float cutoff, float width, bool derivatives, "
          "Tensor? edge_beta) -> (Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(qcmlforge, CPU, m) {
    m.impl("sparse_atm", &compute);
}
