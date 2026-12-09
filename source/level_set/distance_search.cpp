#include <deal.II/base/exceptions.h>
#include <deal.II/base/geometry_info.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/tensor.h>

#include <deal.II/hp/q_collection.h>

#include <deal.II/lac/exceptions.h>
#include <deal.II/lac/lapack_full_matrix.h>
#include <deal.II/lac/vector.h>

#include <deal.II/non_matching/quadrature_generator.h>

#include <meltpooldg/level_set/distance_search.hpp>

#include <array>
#include <cmath>

namespace MeltPoolDG::LevelSet
{
  using namespace dealii;

  template <int dim, typename number>
  DistanceSearch<dim, number>::DistanceSearch(const DoFHandler<dim> &dof_handler,
                                              const VectorType      &level_set,
                                              const unsigned int     max_newton_iterations,
                                              const number           newton_tolerance)
    : fe(dof_handler.get_fe())
    , max_newton_iterations(max_newton_iterations)
    , newton_tolerance(newton_tolerance)
  {
    // The quadrature points of the zero-isosurface of the level set are the starting points of
    // Newton's method. 2 * (fe.degree + 1) quadrature points are used to ensure a good
    // starting point for the Newton iteration.
    //
    const hp::QCollection<1> quadrature_interface(QGauss<1>(2 * (fe.degree + 1)));
    NonMatching::DiscreteQuadratureGenerator<dim> quadrature_generator(quadrature_interface,
                                                                       dof_handler,
                                                                       level_set);

    // 1) collect the locally owned cut cells
    std::vector<CutCell> local_cut_cells;
    for (const auto &cell : dof_handler.active_cell_iterators())
      {
        if (not cell->is_locally_owned())
          continue;

        quadrature_generator.generate(cell);
        // The quadrature points are given in reference space.
        const auto &interface_unit_points =
          quadrature_generator.get_surface_quadrature().get_points();
        if (interface_unit_points.empty())
          continue;

        const Point<dim> origin = cell->vertex(0);
        const number     size   = cell->minimum_vertex_distance();

        if constexpr (running_in_debug_mode())
          {
            // Check that the cell is axis-aligned and square/cubic (in debug mode).
            for (const unsigned int v : cell->vertex_indices())
              Assert(cell->vertex(v).distance(
                       origin + size * GeometryInfo<dim>::unit_cell_vertex(v)) < 1e-10 * size,
                     dealii::ExcMessage(
                       "The closest-point search requires axis-aligned square/cubic cells."));
          }

        std::vector<number> dof_values(fe.n_dofs_per_cell());
        cell->get_dof_values(level_set, dof_values.begin(), dof_values.end());

        local_cut_cells.push_back({origin, size, dof_values, interface_unit_points});
      }

    // 2) gather the cut cells of all processes
    // Note that the cut cells are serialized with Boost, which is used by
    // Utilities::MPI::all_gather().
    for (const auto &cells :
         Utilities::MPI::all_gather(dof_handler.get_mpi_communicator(), local_cut_cells))
      cut_cells.insert(cut_cells.end(), cells.begin(), cells.end());
  }

  template <int dim, typename number>
  bool
  DistanceSearch<dim, number>::has_interface() const
  {
    return not cut_cells.empty();
  }

  template <int dim, typename number>
  typename DistanceSearch<dim, number>::Result
  DistanceSearch<dim, number>::distance(const Point<dim>  &x,
                                        const unsigned int start_cut_cell_index) const
  {
    Result result;

    // Search the closest point in the cut cell with the given index.
    const auto search_cut_cell = [&](const unsigned int cut_cell_index) {
      const CutCell &cell = cut_cells[cut_cell_index];
      // Convert the point to unit coordinates of the cell. The search is performed in unit
      // coordinates.
      const Point<dim> x_unit = cell.to_unit(x);
      // Compute the distance of x to the cell (zero if x lies inside the cell). The closest point
      // in the cell is obtained by clamping each unit coordinate to [0,1]. Since the interface
      // part of the cell lies inside the cell, this distance is a lower bound of the distance of
      // x to this interface part.
      const number distance_to_cell =
        cell.size * x_unit.distance(GeometryInfo<dim>::project_to_unit_cell(x_unit));

      // Skip the cell if it is farther away than the closest point found so far
      if (distance_to_cell >= result.distance)
        return;

      const number distance = distance_to_interface_in_cell(cell, x);
      if (distance < result.distance)
        {
          result.distance       = distance;
          result.cut_cell_index = cut_cell_index;
        }
    };

    // Search the start cell first: if it contains the closest point or a point close to it, the
    // distance found so far is small, and most of the other cells are skipped.
    const bool has_start_cell = start_cut_cell_index < cut_cells.size();
    if (has_start_cell)
      search_cut_cell(start_cut_cell_index);

    for (unsigned int cut_cell_index = 0; cut_cell_index < cut_cells.size(); ++cut_cell_index)
      if (not has_start_cell or cut_cell_index != start_cut_cell_index)
        search_cut_cell(cut_cell_index);

    return result;
  }

  template <int dim, typename number>
  number
  DistanceSearch<dim, number>::distance_to_interface_in_cell(const CutCell    &cell,
                                                             const Point<dim> &x_real) const
  {
    // Maximum length of a Newton step in unit coordinates.
    // Note that this parameter is intended not to be changed by the user, since it is only used
    // to avoid divergence of the Newton iteration.
    constexpr number max_step = 0.5;

    // The search is performed in unit coordinates: since the cell is a cube, distances are only
    // scaled by the cell size.
    const Point<dim> x = cell.to_unit(x_real);

    // start from the nearest interface point
    Point<dim> y = *std::min_element(cell.interface_unit_points.begin(),
                                     cell.interface_unit_points.end(),
                                     /* comparison function */
                                     [&x](const Point<dim> &a, const Point<dim> &b) {
                                       return x.distance_square(a) < x.distance_square(b);
                                     });

    // Evaluate the level-set and its derivatives at the point p (in unit coordinates).
    const auto evaluate =
      [&](const Point<dim> &p, number &value, Tensor<1, dim> &gradient, Tensor<2, dim> &hessian) {
        value    = 0.;
        gradient = 0.;
        hessian  = 0.;
        for (unsigned int i = 0; i < fe.n_dofs_per_cell(); ++i)
          {
            value += cell.dof_values[i] * fe.shape_value(i, p);
            gradient += cell.dof_values[i] * fe.shape_grad(i, p);
            hessian += cell.dof_values[i] * fe.shape_grad_grad(i, p);
          }
      };

    // The starting point lies on the interface, so its distance to x is a valid upper bound of the
    // distance. It serves as a fallback if Newton's method does not converge.
    number distance = x.distance(y);

    number         lambda = 0.; // Lagrange multiplier
    number         value  = 0.;
    Tensor<1, dim> gradient;
    Tensor<2, dim> hessian;

    // Solve the linear system of Newton's method for the unknowns y and lambda:
    //   y - x + lambda * gradient = 0   (rows 0 to dim - 1)
    //   value                     = 0   (row dim)
    // The coordinates i with fixed[i] = true are fixed, i.e., their row is replaced by step_i = 0
    // and their column is dropped. Returns false if the matrix is singular.
    const auto solve_newton_step =
      [&](const std::array<bool, dim> &fixed, Tensor<1, dim> &step, number &lambda_step) {
        LAPACKFullMatrix<number> jacobian(dim + 1, dim + 1);
        Vector<number>           rhs(dim + 1);
        for (unsigned int i = 0; i < dim; ++i)
          {
            if (fixed[i])
              {
                jacobian(i, i) = 1.;
                continue;
              }

            for (unsigned int j = 0; j < dim; ++j)
              if (not fixed[j])
                jacobian(i, j) = (i == j ? 1. : 0.) + lambda * hessian[i][j];

            jacobian(i, dim) = gradient[i];
            jacobian(dim, i) = gradient[i];
            rhs(i)           = -(y[i] - x[i] + lambda * gradient[i]);
          }
        rhs(dim) = -value;

        // The matrix is singular if x is the center of curvature, e.g., the center of a circle:
        // all points in the neighborhood of y are equally close.
        try
          {
            jacobian.compute_lu_factorization();
          }
        catch (const LACExceptions::ExcSingular &)
          {
            return false;
          }

        jacobian.solve(rhs); // rhs now contains the steps of y and lambda

        for (unsigned int i = 0; i < dim; ++i)
          step[i] = rhs(i);
        lambda_step = rhs(dim);
        return true;
      };

    for (unsigned int iteration = 0; iteration < max_newton_iterations; ++iteration)
      {
        // level-set and its derivatives at y
        evaluate(y, value, gradient, hessian);

        // Safeguard against zero gradient to avoid division by zero. That's rare, because the
        // starting points lie on the interface, where the gradient is normally not zero.
        if (gradient.norm() == 0.)
          break;

        // The initial value of lambda follows from the product of the gradient with
        // y - x + lambda * gradient = 0.
        if (iteration == 0)
          lambda = (x - y) * gradient / gradient.norm_square();

        // Active-set Newton method: the closest point is searched inside the cell, i.e., subject to
        // the bounds 0 <= y_i <= 1. A coordinate of y that lies on a face of the cell and whose
        // step points outwards is fixed, and Newton's method solves the minimization restricted to
        // the face. (In optimization terminology, the bound of a fixed coordinate is an active
        // constraint.) This is essential, since the discrete interface of a continuous level-set
        // has kinks at the faces of the cells, where the closest point is located for a whole range
        // of points x. Without the restriction to the face, the iterates would get stuck at the
        // face off the interface. The fixed coordinates are determined anew in each iteration:
        // starting without fixed coordinates, coordinates whose step points outwards are fixed
        // until the step is admissible. Since at least one coordinate is fixed per pass, at most
        // dim + 1 systems are solved.
        std::array<bool, dim> fixed{};
        Tensor<1, dim>        step;
        number                lambda_step = 0.;
        bool                  singular    = false;
        while (true)
          {
            if (not solve_newton_step(fixed, step, lambda_step))
              {
                singular = true;
                break;
              }

            bool fixed_set_changed = false;
            for (unsigned int i = 0; i < dim; ++i)
              if (not fixed[i] and ((y[i] <= 0. and step[i] < 0.) or (y[i] >= 1. and step[i] > 0.)))
                {
                  fixed[i] = true; // coordinate i is fixed on its face
                  fixed_set_changed =
                    true; // the system must be solved again with the new fixed set
                }

            if (not fixed_set_changed)
              break;
          }
        if (singular)
          break;

        // limit the step length (damped Newton method)
        const number step_norm = step.norm();
        if (step_norm > max_step)
          {
            const number factor = max_step / step_norm; // factor < 1
            step *= factor;
            lambda_step *= factor;
          }
        lambda += lambda_step;

        // stay inside the cell
        const Point<dim> y_old = y;
        y                      = GeometryInfo<dim>::project_to_unit_cell(y + step);

        if (y.distance(y_old) < newton_tolerance)
          break;
      }

    // Distance of the final iterate y. The final iterate lies on the zero level set only after
    // convergence; otherwise (e.g., after an early exit due to a singular Jacobian or if the
    // maximum number of iterations is reached) it may lie off the interface. In such a case, the
    // distance is not accepted, and we use the initial distance of the starting point instead.
    evaluate(y, value, gradient, hessian);
    if (gradient.norm() > 0. and std::abs(value) / gradient.norm() < newton_tolerance)
      distance = std::min(distance, x.distance(y));

    // scale the distance back to real coordinates
    return cell.size * distance;
  }

  template class DistanceSearch<1, double>;
  template class DistanceSearch<2, double>;
  template class DistanceSearch<3, double>;
} // namespace MeltPoolDG::LevelSet
