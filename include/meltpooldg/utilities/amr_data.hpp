#pragma once

#include <deal.II/base/parameter_handler.h>

#include <meltpooldg/utilities/enum.hpp>

#include <vector>

namespace MeltPoolDG
{
  namespace AMR
  {
    /**
     * An enumeration of the AMR strategies provided by the library that decide which cells are
     * refined or coarsened. Whether a specific strategy is also supported depend on the application
     * and the available data. The following strategies are currently supported by the library:
     *
     * - `indicator`: Cells are flagged by the AMR indicator of the solution. See amr_indicators.hpp
     *                for more information on the available indicators.
     * - `surface`: Cells near any surfaces in the field are flagged for refinement. See
     *              amr_regions.hpp for more information on how to define surfaces.
     */
    BETTER_ENUM(Strategy, char, indicator, surface)
  } // namespace AMR

  template <typename number>
  struct AdaptiveMeshingData
  {
    bool         do_amr                                     = false;
    bool         do_not_modify_boundary_cells               = false;
    number       upper_perc_to_refine                       = 0.0;
    number       lower_perc_to_coarsen                      = 0.0;
    int          n_initial_refinement_cycles                = 0;
    int          every_n_step                               = 1;
    unsigned int max_grid_refinement_level                  = 12;
    int          min_grid_refinement_level                  = -1;
    int          min_cells_marked_for_refinement            = 1;
    number       indicator_min_value_to_mark_for_refinement = 0.0;
    bool         solution_transfer_average_values           = false;

    /// A vector storing the AMR strategies that are applied if AMR is enabled. Each entry is one
    /// strategy, and a cell is flagged for refinement if any of the strategies flags it.
    std::vector<AMR::Strategy> strategies;

    void
    add_parameters(dealii::ParameterHandler &prm);

    void
    post(const unsigned int global_refinements, const bool load_restart_data);
  };

} // namespace MeltPoolDG
