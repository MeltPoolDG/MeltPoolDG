#include <gtest/gtest.h>

#include <deal.II/base/function.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/fe_q.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria.h>

#include <deal.II/numerics/vector_tools.h>

#include <meltpooldg/level_set/distance_search.hpp>

#include <cmath>
#include <functional>
#include <limits>

namespace MeltPoolDG::LevelSet
{
  namespace
  {
    using namespace dealii;

    /// Level-set field on [-1,1]^dim, interpolated from the function @p phi.
    template <int dim>
    struct LevelSetField
    {
      Triangulation<dim>                         triangulation;
      FE_Q<dim>                                  fe;
      DoFHandler<dim>                            dof_handler;
      LinearAlgebra::distributed::Vector<double> level_set;

      LevelSetField(const std::function<double(const Point<dim> &)> &phi,
                    const unsigned int                               degree        = 2,
                    const unsigned int                               n_refinements = 3)
        : fe(degree)
      {
        GridGenerator::hyper_cube(triangulation, -1., 1.);
        triangulation.refine_global(n_refinements);
        dof_handler.reinit(triangulation);
        dof_handler.distribute_dofs(fe);
        level_set.reinit(dof_handler.n_dofs());
        VectorTools::interpolate(dof_handler,
                                 ScalarFunctionFromFunctionObject<dim>(phi),
                                 level_set);
      }

      DistanceSearch<dim, double>
      search() const
      {
        return {dof_handler, level_set, /*max_newton_iterations*/ 20, /*newton_tolerance*/ 1e-12};
      }
    };

    /// Uniform lattice of n^dim points in [-half_width, half_width]^dim.
    template <int dim>
    std::vector<Point<dim>>
    lattice(const double half_width, const unsigned int n)
    {
      std::vector<Point<dim>> points;
      for (unsigned int i = 0; i < Utilities::pow(n, dim); ++i)
        {
          Point<dim>   p;
          unsigned int index = i;
          for (unsigned int d = 0; d < dim; ++d, index /= n)
            p[d] = -half_width + 2. * half_width * (index % n) / (n - 1);
          points.push_back(p);
        }
      return points;
    }

    /// Number of lattice points per direction in the sphere tests (fewer in 3D to limit the
    /// runtime). The number is odd, so that the center is a lattice point.
    template <int dim>
    constexpr unsigned int n_lattice_points = (dim == 2) ? 7 : 5;

    /// Maximum error of the computed distance at the lattice points compared to @p exact_distance.
    template <int dim>
    double
    max_error(const LevelSetField<dim>                        &field,
              const std::function<double(const Point<dim> &)> &exact_distance,
              const std::vector<Point<dim>>                   &points)
    {
      const auto search = field.search();
      double     error  = 0.;
      for (const auto &p : points)
        error = std::max(error, std::abs(search.distance(p).distance - exact_distance(p)));
      return error;
    }

    /// Plane not aligned with the grid. A linear level-set is represented exactly by FE_Q(1), so
    /// the distance is exact up to the Newton tolerance. The lattice is chosen such that the
    /// closest points lie inside the domain.
    template <int dim>
    void
    test_plane()
    {
      Tensor<1, dim> n;
      for (unsigned int d = 0; d < dim; ++d)
        n[d] = d + 1.;
      n /= n.norm();
      const auto phi = [&](const Point<dim> &p) { return n * p - 0.1; };

      const LevelSetField<dim> field(phi, /*degree*/ 1);
      EXPECT_LT(max_error<dim>(
                  field,
                  [&](const Point<dim> &p) { return std::abs(phi(p)); },
                  lattice<dim>(0.3, 5)),
                1e-10);
    }

    /// Circle/sphere with radius 0.6 represented by phi = |x|^2 - R^2, which is not a signed
    /// distance function. Since FE_Q(2) represents phi exactly, the discrete interface is the exact
    /// circle/sphere, and the distance is exact up to the Newton tolerance. The lattice contains
    /// points far away from the interface and the center, where the Newton matrix is singular.
    template <int dim>
    void
    test_sphere_quadratic_level_set()
    {
      constexpr double R     = 0.6;
      const auto       phi   = [](const Point<dim> &p) { return p.norm_square() - R * R; };
      const auto       exact = [](const Point<dim> &p) { return std::abs(p.norm() - R); };

      const LevelSetField<dim> field(phi);
      EXPECT_LT(max_error<dim>(field, exact, lattice<dim>(0.9, n_lattice_points<dim>)), 1e-10);
    }

    /// Level-set without zero isosurface.
    template <int dim>
    void
    test_no_interface()
    {
      const LevelSetField<dim> field([](const Point<dim> &) { return 1.; });
      const auto               search = field.search();

      EXPECT_FALSE(search.has_interface());
      const auto result = search.distance(Point<dim>());
      EXPECT_EQ(result.distance, std::numeric_limits<double>::infinity());
      EXPECT_EQ(result.cut_cell_index, dealii::numbers::invalid_unsigned_int);
    }
  } // namespace

  TEST(DistanceSearchTest, Plane2D)
  {
    test_plane<2>();
  }

  TEST(DistanceSearchTest, Plane3D)
  {
    test_plane<3>();
  }

  TEST(DistanceSearchTest, SphereQuadraticLevelSet2D)
  {
    test_sphere_quadratic_level_set<2>();
  }

  TEST(DistanceSearchTest, SphereQuadraticLevelSet3D)
  {
    test_sphere_quadratic_level_set<3>();
  }

  TEST(DistanceSearchTest, NoInterface2D)
  {
    test_no_interface<2>();
  }
} // namespace MeltPoolDG::LevelSet
