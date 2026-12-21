// ASPECT 3.0.0 plugins for tectonics/aspect_arcay.py (reproduction of Arcay, Abecassis & Lallemand 2023, EPSL 618:118272),
// built as a separate shared library, ASPECT itself unchanged. All numbers come from the input file (PARAM_AUDIT 11.21).
//
// Material model "arcay": the rheology of Arcay et al. 2020 (Solid Earth 11:37) eqs. 2-4, as used in Arcay 2023:
//   yield stress     tau_y = C0 + gamma rho_ref g z                       (z depth, lithostatic pressure)
//   pseudo-brittle   nu_b  = tau_y e^(1/np - 1) e_ref^(-1/np)
//   dislocation      nu_d  = B0^(-1/n) exp((E + Va rho_ref g z)/(n R T)) e^(1/n - 1)
//   effective        nu    = (1/nu_d + 1/nu_b)^-1,   e = max(c * eII, e_min)  (Arcay's strain-rate invariant)
// ASPECT viscosity eta = k * nu, so that ASPECT's tau_II = 2 eta eII = k * (Arcay's tau = nu e) when c = 2.
// c and k are the two convention factors of PARAM_AUDIT 11.21. Crust (sum of all compositional fields, all crust rock:
// both plate crusts and the fault gouge) and mantle viscosities are averaged harmonically by crust fraction.
// Density rho_ref (1 - alpha (T - Ts)), constant alpha, Cp, k = kappa rho_ref Cp; incompressible. Optional field "raft"
// (thickened arc crust, E-1211-02): its rho_ref is "Raft density" (mixed linearly by fraction); it is crust in the rheology.
//
// Postprocessor "arcay force": Arcay 2023 supplement S2 eq. 1, Fres = int_0^zc (-sigma_xx - p_lith) dz on vertical lines
// x = const, sigma_xx = -p + 2 eta (deviatoric strain rate)_xx, p_lith the density of the same line integrated downwards.
// Written to the statistics file, in N/m (compression positive).

#include <aspect/material_model/interface.h>
#include <aspect/postprocess/interface.h>
#include <aspect/simulator_access.h>
#include <aspect/geometry_model/interface.h>
#include <aspect/gravity_model/interface.h>
#include <aspect/global.h>

#include <deal.II/base/mpi.h>
#include <deal.II/base/quadrature.h>
#include <deal.II/base/table_handler.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/base/bounding_box.h>
#include <deal.II/base/timer.h>

#include <cmath>
#include <sstream>
#include <limits>

namespace aspect
{
  namespace MaterialModel
  {
    using namespace dealii;

    template <int dim>
    class Arcay : public MaterialModel::Interface<dim>, public ::aspect::SimulatorAccess<dim>
    {
      public:
        bool is_compressible () const override
        {
          return false;
        }

        void initialize () override
        {
          raft = this->introspection().compositional_name_exists("raft")
                 ? static_cast<int>(this->introspection().compositional_index_for_name("raft")) : -1;
          AssertThrow(raft < 0 || std::isfinite(rho_raft), ExcMessage("Arcay model: field raft needs Raft density"));
        }

        double viscosity_of (const double e, const double T, const double z, const double E, const double gamma) const
        {
          const double tau_y = C0 + gamma * rho0 * g * z;
          const double nu_b = tau_y * std::pow(e, 1. / np - 1.) * std::pow(e_ref, -1. / np);
          const double nu_d = std::pow(B0, -1. / n) * std::exp((E + Va * rho0 * g * z) / (n * R * std::max(T, 1.)))
                              * std::pow(e, 1. / n - 1.);
          return 1. / (1. / nu_d + 1. / nu_b);
        }

        void evaluate (const MaterialModelInputs<dim> &in, MaterialModelOutputs<dim> &out) const override
        {
          // first nonlinear iteration of the first step: no velocity yet, Arcay's reference strain rate instead
          const bool first = !this->simulator_is_past_initialization()
                             || (this->get_timestep_number() == 0 && this->get_nonlinear_iteration() == 0);
          for (unsigned int i = 0; i < in.n_evaluation_points(); ++i)
            {
              const double T = in.temperature[i];
              const double z = std::max(this->get_geometry_model().depth(in.position[i]), 0.);
              double fc = 0.;
              for (unsigned int c = 0; c < in.composition[i].size(); ++c)
                fc += in.composition[i][c];
              fc = std::min(std::max(fc, 0.), 1.);

              double e = e_ref;
              if (!first && in.strain_rate.size() > 0)
                e = std::max(c_conv * std::sqrt(std::max(-second_invariant(deviator(in.strain_rate[i])), 0.)), e_min);
              const double nu_m = viscosity_of(e, T, z, E_m, gamma_m);
              const double nu_c = viscosity_of(e, T, z, E_c, gamma_c);
              const double nu = 1. / ((1. - fc) / nu_m + fc / nu_c);
              out.viscosities[i] = std::min(std::max(k_conv * nu, eta_min), eta_max);

              // no raft field: rho_raft is NaN and 0 * NaN = NaN, so the raft term must be skipped, not multiplied by 0
              const double rho_ref = raft < 0 ? rho0 : rho0 - std::min(std::max(in.composition[i][raft], 0.), 1.) * (rho0 - rho_raft);
              out.densities[i] = rho_ref * (1. - alpha * (T - Ts));
              out.thermal_expansion_coefficients[i] = alpha;
              out.specific_heat[i] = cp;
              out.thermal_conductivities[i] = kappa * rho0 * cp;
              out.compressibilities[i] = 0.;
              out.entropy_derivative_pressure[i] = 0.;
              out.entropy_derivative_temperature[i] = 0.;
              for (unsigned int c = 0; c < in.composition[i].size(); ++c)
                out.reaction_terms[i][c] = 0.;
            }
        }

        static void declare_parameters (ParameterHandler &prm)
        {
          prm.enter_subsection("Material model");
          prm.enter_subsection("Arcay model");
          for (const char *name : {"Reference density", "Surface temperature", "Thermal expansivity", "Heat capacity",
                                   "Thermal diffusivity", "Gravity", "Cohesion", "Yield increase mantle", "Yield increase crust",
                                   "Brittle exponent", "Reference strain rate", "Minimum strain rate", "Prefactor",
                                   "Stress exponent", "Activation energy mantle", "Activation energy crust",
                                   "Activation volume", "Gas constant", "Strain rate convention factor",
                                   "Stress convention factor", "Minimum viscosity", "Maximum viscosity"})
            prm.declare_entry(name, "nan", Patterns::Anything(), "see tectonics/aspect_arcay_plugin.cc");
          prm.declare_entry("Raft density", "nan", Patterns::Anything(), "only with a field named raft");
          prm.leave_subsection();
          prm.leave_subsection();
        }

        void parse_parameters (ParameterHandler &prm) override
        {
          prm.enter_subsection("Material model");
          prm.enter_subsection("Arcay model");
          const auto d = [&](const char *name)
          {
            const double v = Utilities::string_to_double(prm.get(name));
            AssertThrow(std::isfinite(v), ExcMessage(std::string("Arcay model: set ") + name));
            return v;
          };
          rho0 = d("Reference density"); Ts = d("Surface temperature"); alpha = d("Thermal expansivity");
          cp = d("Heat capacity"); kappa = d("Thermal diffusivity"); g = d("Gravity"); C0 = d("Cohesion");
          gamma_m = d("Yield increase mantle"); gamma_c = d("Yield increase crust"); np = d("Brittle exponent");
          e_ref = d("Reference strain rate"); e_min = d("Minimum strain rate"); B0 = d("Prefactor");
          n = d("Stress exponent"); E_m = d("Activation energy mantle"); E_c = d("Activation energy crust");
          Va = d("Activation volume"); R = d("Gas constant"); c_conv = d("Strain rate convention factor");
          k_conv = d("Stress convention factor"); eta_min = d("Minimum viscosity"); eta_max = d("Maximum viscosity");
          rho_raft = Utilities::string_to_double(prm.get("Raft density"));
          prm.leave_subsection();
          prm.leave_subsection();
          this->model_dependence.viscosity = NonlinearDependence::temperature | NonlinearDependence::strain_rate
                                             | NonlinearDependence::compositional_fields;
          this->model_dependence.density = NonlinearDependence::temperature | NonlinearDependence::compositional_fields;
          this->model_dependence.compressibility = NonlinearDependence::none;
          this->model_dependence.specific_heat = NonlinearDependence::none;
          this->model_dependence.thermal_conductivity = NonlinearDependence::none;
        }

      private:
        double rho0, Ts, alpha, cp, kappa, g, C0, gamma_m, gamma_c, np, e_ref, e_min, B0, n, E_m, E_c, Va, R,
               c_conv, k_conv, eta_min, eta_max, rho_raft = std::numeric_limits<double>::quiet_NaN();
        int raft = -1;
    };
  }

  namespace Postprocess
  {
    using namespace dealii;

    template <int dim>
    class ArcayForce : public Postprocess::Interface<dim>, public ::aspect::SimulatorAccess<dim>
    {
      public:
        std::pair<std::string, std::string> execute (TableHandler &statistics) override
        {
          const double t = this->get_time();
          if (!std::isnan(last_time) && t < last_time + interval)
            return {"", ""};
          last_time = t;
          const unsigned int nz = static_cast<unsigned int>(std::lround(zc / dz)), nx = xs.size();
          std::vector<double> sxx(nx * nz, 0.), rho(nx * nz, 0.), cnt(nx * nz, 0.);
          std::vector<double> sxx_s(nx * nz), rho_s(nx * nz), cnt_s(nx * nz);
          const double top = this->get_geometry_model().maximal_depth();   // box: the top is at y = height
          // own timer so the run's timing table shows this postprocessor's cost by itself (E-1211-22)
          TimerOutput::Scope timer(this->get_computing_timer(), "Postprocessing: arcay force");
          // each process walks only its own cells and evaluates the sample points inside the cells that cross a
          // sampling line; a global point search on every process (tried with and without an R-tree cache) kept
          // postprocessing at ~83% of the run time (E-1211-21, E-1211-22). A point on a shared edge belongs to the
          // cell where its unit coordinates lie in [0, 1) (half-open), so it is counted once.
          const double eps = 1e-10;
          for (const auto &cell : this->get_dof_handler().active_cell_iterators())
            if (cell->is_locally_owned())
              {
                const BoundingBox<dim> bb = cell->bounding_box();
                for (unsigned int ix = 0; ix < nx; ++ix)
                  {
                    if (xs[ix] < bb.lower_bound(0) - eps * dz || xs[ix] > bb.upper_bound(0) + eps * dz)
                      continue;
                    const int j0 = std::max(0, static_cast<int>(std::floor((top - bb.upper_bound(dim - 1)) / dz - 0.5)));
                    const int j1 = std::min(static_cast<int>(nz) - 1,
                                            static_cast<int>(std::ceil((top - bb.lower_bound(dim - 1)) / dz - 0.5)));
                    for (int j = j0; j <= j1; ++j)
                      {
                        Point<dim> p;
                        p[0] = xs[ix];
                        p[dim - 1] = top - (j + 0.5) * dz;
                        Point<dim> pu;
                        try
                          {
                            pu = this->get_mapping().transform_real_to_unit_cell(cell, p);
                          }
                        catch (...)
                          {
                            continue;
                          }
                        bool inside = true;
                        for (unsigned int d = 0; d < dim; ++d)
                          inside = inside && pu[d] >= -eps && pu[d] < 1. - eps;
                        if (!inside)
                          continue;
                        sample(cell, p, pu, ix * nz + j, sxx, rho, cnt);
                      }
                  }
              }
          Utilities::MPI::sum(sxx, this->get_mpi_communicator(), sxx_s);
          Utilities::MPI::sum(rho, this->get_mpi_communicator(), rho_s);
          Utilities::MPI::sum(cnt, this->get_mpi_communicator(), cnt_s);
          std::ostringstream screen;
          for (unsigned int ix = 0; ix < nx; ++ix)
            {
              double plith = 0., F = 0.;
              for (unsigned int j = 0; j < nz && std::isfinite(F); ++j)
                {
                  const unsigned int k = ix * nz + j;
                  if (cnt_s[k] == 0.)
                    {
                      F = std::numeric_limits<double>::quiet_NaN();
                      break;
                    }
                  const double rg = rho_s[k] / cnt_s[k];
                  F += (-sxx_s[k] / cnt_s[k] - (plith + rg * dz / 2.)) * dz;
                  plith += rg * dz;
                }
              const std::string name = "Fres x=" + std::to_string(static_cast<int>(std::lround(xs[ix] / 1e3))) + " km (N/m)";
              statistics.add_value(name, F);
              statistics.set_precision(name, 6);
              statistics.set_scientific(name, true);
              screen << F / 1e12 << ' ';
            }
          return {"Fres (TN/m):", screen.str()};
        }

        static void declare_parameters (ParameterHandler &prm)
        {
          prm.enter_subsection("Postprocess");
          prm.enter_subsection("Arcay force");
          prm.declare_entry("X positions", "", Patterns::List(Patterns::Double()), "m");
          prm.declare_entry("Compensation depth", "nan", Patterns::Anything(), "m");
          prm.declare_entry("Sampling step", "nan", Patterns::Anything(), "m");
          prm.declare_entry("Time between outputs", "nan", Patterns::Anything(), "years");
          prm.leave_subsection();
          prm.leave_subsection();
        }

        void parse_parameters (ParameterHandler &prm) override
        {
          prm.enter_subsection("Postprocess");
          prm.enter_subsection("Arcay force");
          xs = Utilities::string_to_double(Utilities::split_string_list(prm.get("X positions")));
          zc = Utilities::string_to_double(prm.get("Compensation depth"));
          dz = Utilities::string_to_double(prm.get("Sampling step"));
          interval = Utilities::string_to_double(prm.get("Time between outputs")) * year_in_seconds;
          AssertThrow(std::isfinite(zc) && std::isfinite(dz) && std::isfinite(interval) && !xs.empty(),
                      ExcMessage("Arcay force: set all parameters"));
          prm.leave_subsection();
          prm.leave_subsection();
        }

      private:
        // material state at one sample point p (unit coordinates pu in cell): adds sigma_xx and rho*g to slot k
        void sample (const typename DoFHandler<dim>::active_cell_iterator &cell, const Point<dim> &p, const Point<dim> &pu,
                     const unsigned int k, std::vector<double> &sxx, std::vector<double> &rho, std::vector<double> &cnt) const
        {
          const Quadrature<dim> q(GeometryInfo<dim>::project_to_unit_cell(pu));
          FEValues<dim> fev(this->get_mapping(), this->get_fe(), q,
                            update_values | update_gradients | update_quadrature_points);
          fev.reinit(cell);
          MaterialModel::MaterialModelInputs<dim> in(fev, cell, this->introspection(), this->get_solution());
          MaterialModel::MaterialModelOutputs<dim> out(1, this->n_compositional_fields());
          this->get_material_model().evaluate(in, out);
          sxx[k] += -in.pressure[0] + 2. * out.viscosities[0] * deviator(in.strain_rate[0])[0][0];
          rho[k] += out.densities[0] * this->get_gravity_model().gravity_vector(p).norm();
          cnt[k] += 1.;
        }

        std::vector<double> xs;
        double zc, dz, interval, last_time = std::numeric_limits<double>::quiet_NaN();
    };
  }
}

namespace aspect
{
  namespace MaterialModel
  {
    ASPECT_REGISTER_MATERIAL_MODEL(Arcay, "arcay",
                                   "Rheology of Arcay et al. 2020 eqs. 2-4 (tectonics/aspect_arcay_plugin.cc).")
  }
  namespace Postprocess
  {
    ASPECT_REGISTER_POSTPROCESSOR(ArcayForce, "arcay force",
                                  "Arcay 2023 supplement S2 eq. 1 resulting force on vertical lines.")
  }
}
