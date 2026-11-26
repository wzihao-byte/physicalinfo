param(
    [ValidateRange(1, 56)]
    [int[]]$Rounds = @(1..29),
    [switch]$Recompute,
    [string]$Python = (Join-Path ([Environment]::GetFolderPath('UserProfile')) '.conda\envs\CSI2PointCloud\python.exe')
)

$ErrorActionPreference = 'Stop'

function Invoke-Experiment([string[]]$Command, [string]$Interpreter = $Python) {
    if ($Recompute -and $Command[0] -eq 'rfread.physical_cycle') {
        $Command += '--recompute'
    }
    & $Interpreter -B -m @Command
    if ($LASTEXITCODE -ne 0) {
        throw "Experiment failed ($LASTEXITCODE): $($Command -join ' ')"
    }
}

$widarFiles = @{
    pilot = 'results\physical_cycles\06\observations.npz'
    confirmation = 'results\physical_cycles\07\confirmation.npz'
    challenge = 'results\physical_cycles\09\challenge.npz'
    bridge = 'results\physical_cycles\11\bridge.npz'
    transfer9 = 'results\physical_cycles\12\transfer9.npz'
    room1panel = 'results\physical_cycles\13\room1panel.npz'
    room1check5 = 'results\physical_cycles\14\room1check5.npz'
    room1clap = 'results\physical_cycles\15\room1clap.npz'
    room1slide = 'results\physical_cycles\16\room1slide.npz'
    room1drawo = 'results\physical_cycles\17\room1drawo.npz'
}
$widarSteps = @{
    6 = @{ Module = 'rfread.widar_holdout'; Cohorts = @('pilot') }
    7 = @{ Module = 'rfread.widar_confirmation'; Cohorts = @('pilot', 'confirmation') }
    8 = @{ Module = 'rfread.widar_moments'; Cohorts = @('pilot', 'confirmation') }
    9 = @{ Module = 'rfread.widar_shrinkage'; Cohorts = @('pilot', 'confirmation', 'challenge') }
    10 = @{ Module = 'rfread.widar_gain_audit'; Cohorts = @('pilot', 'confirmation', 'challenge') }
    11 = @{ Module = 'rfread.widar_bridge'; Cohorts = @('pilot', 'confirmation', 'bridge') }
    12 = @{ Module = 'rfread.widar_capped_transfer'; Cohorts = @('pilot', 'confirmation', 'challenge', 'transfer9') }
    13 = @{ Module = 'rfread.widar_room_calibration'; Cohorts = @('pilot', 'confirmation', 'challenge', 'room1panel') }
    14 = @{ Module = 'rfread.widar_calibration_budget'; Cohorts = @('pilot', 'confirmation', 'room1panel', 'room1check5') }
    15 = @{ Module = 'rfread.widar_latent_traces'; Cohorts = @('pilot', 'confirmation', 'room1panel', 'room1clap') }
    16 = @{ Module = 'rfread.widar_joint_views'; Cohorts = @('pilot', 'confirmation', 'room1panel', 'room1clap', 'room1slide') }
    17 = @{ Module = 'rfread.widar_fixed_term'; Cohorts = @('pilot', 'confirmation', 'room1panel', 'room1clap', 'room1slide', 'room1drawo') }
    18 = @{ Module = 'rfread.widar_draw_rooms'; Cohorts = @('pilot', 'confirmation') }
    19 = @{ Module = 'rfread.widar_common_motion'; Cohorts = @('pilot', 'confirmation') }
}
$preparedCohorts = @{}
$drawRoomsReady = $false

$originalMklThreads = $env:MKL_NUM_THREADS
if (-not $env:MKL_NUM_THREADS) {
    $env:MKL_NUM_THREADS = '6'
}
Push-Location -LiteralPath $PSScriptRoot
try {
    foreach ($round in $Rounds) {
        if ($round -le 2) {
            foreach ($objective in @('ce', 'supcon', 'random')) {
                Invoke-Experiment @('rfread.physical_cycle', '--round', "$round", '--objective', $objective)
            }
            if ($round -eq 2) {
                foreach ($objective in @('ce', 'supcon')) {
                    Invoke-Experiment @('rfread.physical_cycle', '--round', '2', '--objective', $objective, '--permutation-seed', '29')
                }
            }
        }
        if ($round -eq 3) {
            Invoke-Experiment @('rfread.physical_targets')
            foreach ($smoother in @('sg5', 'raw', 'sg9')) {
                Invoke-Experiment @('rfread.physical_cycle', '--round', '3', '--smoother', $smoother)
            }
            Invoke-Experiment @('rfread.physical_cycle', '--round', '3', '--objective', 'supcon')
        }
        if ($round -eq 4) {
            Invoke-Experiment @('rfread.physical_holdout')
        }
        if ($round -eq 5) {
            Invoke-Experiment @('rfread.physical_holdout_temporal')
        }
        if ($round -eq 20) {
            if ($Recompute -or -not (Test-Path 'results\physical_cycles\20\observations.npz') -or
                -not (Test-Path 'results\physical_cycles\20\observations_qa.json')) {
                Invoke-Experiment @('rfread.operanet_observations')
            }
            Invoke-Experiment @('rfread.operanet_motion')
        }
        if ($round -eq 21) {
            if (-not (Test-Path 'results\physical_cycles\20\observations.npz') -or
                ($Recompute -and 20 -notin $Rounds)) {
                Invoke-Experiment @('rfread.operanet_observations')
            }
            if (-not (Test-Path 'results\physical_cycles\20\results.json')) {
                Invoke-Experiment @('rfread.operanet_motion')
            }
            Invoke-Experiment @('rfread.operanet_reference', 'freeze')
            if ($Recompute -or -not (Test-Path 'results\physical_cycles\21\observations.npz') -or
                -not (Test-Path 'results\physical_cycles\21\observations_qa.json')) {
                Invoke-Experiment @('rfread.operanet_external_observations')
            }
            Invoke-Experiment @('rfread.operanet_reference', 'score')
            Invoke-Experiment @('rfread.plot_operanet_reference')
        }
        if ($round -in 32,33) {
            $hdfPython = $Python
            if (-not $PSBoundParameters.ContainsKey('Python')) {
                $hdfAvailable = & $Python -B -c "import importlib.util; print(importlib.util.find_spec('h5py') is not None)"
                if ($hdfAvailable -ne 'True') {
                    $hdfPython = (Get-Command python -CommandType Application | Select-Object -First 1).Source
                }
            }
            if ($round -eq 32) {
                Invoke-Experiment @('rfread.radarscenes_motion') $hdfPython
            }
            else {
                Invoke-Experiment @('rfread.radarscenes_replication', '--select') $hdfPython
                Invoke-Experiment @('rfread.radarscenes_replication') $hdfPython
            }
        }
        if ($round -eq 34) {
            Invoke-Experiment @('rfread.coloradar_motion')
        }
        if ($round -eq 35) {
            Invoke-Experiment @('rfread.ulm_doppler')
        }
        if ($round -eq 36) {
            Invoke-Experiment @('rfread.irs_rtvi_motion')
        }
        if ($round -eq 37) {
            Invoke-Experiment @('rfread.irs_rtvi_gravity')
            Invoke-Experiment @('rfread.irs_rtvi_gravity', '--reversed-cone-diagnostic')
        }
        if ($round -eq 38) {
            Invoke-Experiment @('rfread.zf_frgen21_motion')
        }
        if ($round -eq 39) {
            Invoke-Experiment @('rfread.roboloc_g_motion')
            Invoke-Experiment @('rfread.roboloc_g_motion', '--range-diagnostic')
        }
        if ($round -eq 40) {
            Invoke-Experiment @('rfread.roboloc_g_planar')
        }
        if ($round -eq 41) {
            $surfacePython = $Python
            if (-not $PSBoundParameters.ContainsKey('Python')) {
                $zstandardAvailable = & $Python -B -c "import importlib.util; print(importlib.util.find_spec('zstandard') is not None)"
                if ($zstandardAvailable -ne 'True') {
                    $surfacePython = (Get-Command python -CommandType Application | Select-Object -First 1).Source
                }
            }
            Invoke-Experiment @('rfread.coloradar_surface') $surfacePython
            Invoke-Experiment @('rfread.plot_coloradar_surface') $surfacePython
        }
        if ($round -eq 42) {
            Invoke-Experiment @('rfread.delft_reflector')
            Invoke-Experiment @('rfread.delft_reflector_author_diagnostic')
            Invoke-Experiment @('rfread.plot_delft_reflector')
        }
        if ($round -eq 43) {
            Invoke-Experiment @('rfread.edgeradar_ranging')
            Invoke-Experiment @('rfread.plot_edgeradar_ranging')
        }
        if ($round -eq 44) {
            Invoke-Experiment @('rfread.caracto_bearing')
            Invoke-Experiment @('rfread.plot_caracto_bearing')
        }
        if ($round -eq 45) {
            Invoke-Experiment @('rfread.imec_reflector_phase')
            Invoke-Experiment @('rfread.plot_imec_reflector_phase')
        }
        if ($round -eq 46) {
            Invoke-Experiment @('rfread.spatial_yaw')
            Invoke-Experiment @('rfread.audit_spatial_yaw')
            Invoke-Experiment @('rfread.plot_spatial_yaw')
        }
        if ($round -eq 47) {
            $rhinoPython = $Python
            if (-not $PSBoundParameters.ContainsKey('Python')) {
                $rhinoHdfAvailable = & $Python -B -c "import importlib.util; print(importlib.util.find_spec('h5py') is not None)"
                if ($rhinoHdfAvailable -ne 'True') {
                    $rhinoPython = (Get-Command python -CommandType Application | Select-Object -First 1).Source
                }
            }
            Invoke-Experiment @('rfread.rhino_acquire', '--offline') $rhinoPython
            Invoke-Experiment @('rfread.rhino_reference', '--tx', 'output/rhino_cache/tx.h5',
                '--rx', 'output/rhino_cache/rx.h5', '--spheres', 'output/rhino_cache/sphere_1.h5',
                'output/rhino_cache/sphere_2.h5', '--axes', 'output/rhino_cache/rf_axes.npz') $rhinoPython
            Invoke-Experiment @('rfread.rhino_plan') $rhinoPython
            $rhinoPlanSha = (Get-Content -LiteralPath 'results/physical_cycles/47/frame_plan.sha256').Trim()
            Invoke-Experiment @('rfread.rhino_rf_cache', '--offline', '--plan-sha256', $rhinoPlanSha) $rhinoPython
            Invoke-Experiment @('rfread.rhino_score', '--stage', 'freeze') $rhinoPython
            Invoke-Experiment @('rfread.rhino_score') $rhinoPython
            Invoke-Experiment @('rfread.audit_rhino') $rhinoPython
            Invoke-Experiment @('rfread.plot_rhino') $rhinoPython
        }
        if ($round -eq 48) {
            Invoke-Experiment @('rfread.foam_vna_acquire', '--offline')
            Invoke-Experiment @('rfread.foam_vna_score', '--stage', 'freeze')
            Invoke-Experiment @('rfread.foam_vna_score')
            Invoke-Experiment @('rfread.audit_foam_vna', '--output', 'results/physical_cycles/48/audit.json')
            Invoke-Experiment @('rfread.plot_foam_vna')
        }
        if ($round -eq 49) {
            $layeredOriginalOpenBlas = $env:OPENBLAS_NUM_THREADS
            try {
                $env:OPENBLAS_NUM_THREADS = '1'
                Invoke-Experiment @('rfread.layered_delay')
                Invoke-Experiment @('rfread.audit_layered_delay')
                Invoke-Experiment @('rfread.plot_layered_delay')
            }
            finally {
                $env:OPENBLAS_NUM_THREADS = $layeredOriginalOpenBlas
            }
        }
        if ($round -eq 50) {
            Invoke-Experiment @('rfread.ifsttar_gpr_inventory', '--offline')
            Invoke-Experiment @('rfread.ifsttar', '--stage', 'freeze')
            Invoke-Experiment @('rfread.ifsttar')
            Invoke-Experiment @('rfread.audit_ifsttar')
            Invoke-Experiment @('rfread.plot_ifsttar')
        }
        if ($round -eq 51) {
            $kuPreviousOpenBlas = $env:OPENBLAS_NUM_THREADS
            try {
                $env:OPENBLAS_NUM_THREADS = '1'
                Invoke-Experiment @('rfread.ku_ofdm_metadata', '--offline')
                Invoke-Experiment @('rfread.ku_ofdm_reference')
                Invoke-Experiment @('rfread.ku_ofdm_plan')
                $kuPlanHash = (Get-Content -LiteralPath 'results/physical_cycles/51/frame_plan.sha256').Trim()
                Invoke-Experiment @('rfread.ku_ofdm_raw_cache', '--subset', 'empty', '--offline', '--plan-sha256', $kuPlanHash)
                Invoke-Experiment @('rfread.ku_ofdm', '--stage', 'freeze')
                Invoke-Experiment @('rfread.ku_ofdm', '--stage', 'blank')
                $kuCalibration = Get-Content -Raw -LiteralPath 'results/physical_cycles/51/calibration.json' | ConvertFrom-Json
                if ($kuCalibration.passed) {
                    Invoke-Experiment @('rfread.ku_ofdm_raw_cache', '--subset', 'target', '--offline', '--plan-sha256', $kuPlanHash)
                    Invoke-Experiment @('rfread.ku_ofdm', '--stage', 'score')
                }
                Invoke-Experiment @('rfread.audit_ku_ofdm')
                Invoke-Experiment @('rfread.plot_ku_ofdm')
            }
            finally {
                $env:OPENBLAS_NUM_THREADS = $kuPreviousOpenBlas
            }
        }
        if ($round -eq 52) {
            $kuOffsetPreviousOpenBlas = $env:OPENBLAS_NUM_THREADS
            $kuOffsetPreviousMkl = $env:MKL_NUM_THREADS
            try {
                $env:OPENBLAS_NUM_THREADS = '1'
                $env:MKL_NUM_THREADS = $null
                Invoke-Experiment @('rfread.ku_ofdm_offset_cache', '--stage', 'plan')
                Invoke-Experiment @('rfread.ku_ofdm_offset', '--stage', 'freeze')
                $kuOffsetPlanHash = (Get-Content -LiteralPath 'results/physical_cycles/52/frame_plan.sha256').Trim()
                Invoke-Experiment @('rfread.ku_ofdm_offset_cache', '--stage', 'empty', '--offline', '--plan-sha256', $kuOffsetPlanHash)
                Invoke-Experiment @('rfread.ku_ofdm_offset', '--stage', 'blank')
                $kuOffsetCalibration = Get-Content -Raw -LiteralPath 'results/physical_cycles/52/calibration.json' | ConvertFrom-Json
                if ($kuOffsetCalibration.passed) {
                    Invoke-Experiment @('rfread.ku_ofdm_offset_cache', '--stage', 'target', '--offline', '--plan-sha256', $kuOffsetPlanHash)
                    Invoke-Experiment @('rfread.ku_ofdm_offset', '--stage', 'score')
                }
                Invoke-Experiment @('rfread.audit_ku_ofdm_offset')
                Invoke-Experiment @('rfread.plot_ku_ofdm_offset')
            }
            finally {
                $env:OPENBLAS_NUM_THREADS = $kuOffsetPreviousOpenBlas
                $env:MKL_NUM_THREADS = $kuOffsetPreviousMkl
            }
        }
        if ($round -eq 53) {
            $ddoPreviousOpenBlas = $env:OPENBLAS_NUM_THREADS
            $ddoPreviousMkl = $env:MKL_NUM_THREADS
            try {
                $env:OPENBLAS_NUM_THREADS = '1'
                $env:MKL_NUM_THREADS = '1'
                Invoke-Experiment @('rfread.ddoas_acquire', '--offline')
                Invoke-Experiment @('rfread.ddoas_reference')
                Invoke-Experiment @('rfread.ddoas', '--stage', 'freeze')
                Invoke-Experiment @('rfread.ddoas', '--stage', 'score')
                Invoke-Experiment @('rfread.audit_ddoas')
                Invoke-Experiment @('rfread.plot_ddoas')
            }
            finally {
                $env:OPENBLAS_NUM_THREADS = $ddoPreviousOpenBlas
                $env:MKL_NUM_THREADS = $ddoPreviousMkl
            }
        }
        if ($round -eq 54) {
            Invoke-Experiment @('rfread.eidc_wasatch_acquire', '--offline')
            Invoke-Experiment @('rfread.eidc_wasatch_reference')
            Invoke-Experiment @('rfread.audit_eidc_wasatch')
            Invoke-Experiment @('rfread.plot_eidc_wasatch')
        }
        if ($round -eq 55) {
            $csrrPreviousOpenBlas = $env:OPENBLAS_NUM_THREADS
            $csrrPreviousMkl = $env:MKL_NUM_THREADS
            try {
                $env:OPENBLAS_NUM_THREADS = '1'
                $env:MKL_NUM_THREADS = '1'
                Invoke-Experiment @('rfread.csrr_mendeley_acquire', '--offline')
                Invoke-Experiment @('rfread.csrr_reference')
                Invoke-Experiment @('rfread.csrr_mixtures', '--stage', 'freeze')
                Invoke-Experiment @('rfread.csrr_mixtures', '--stage', 'score')
                Invoke-Experiment @('rfread.audit_csrr')
                Invoke-Experiment @('rfread.plot_csrr')
            }
            finally {
                $env:OPENBLAS_NUM_THREADS = $csrrPreviousOpenBlas
                $env:MKL_NUM_THREADS = $csrrPreviousMkl
            }
        }
        if ($round -eq 56) {
            $resPreviousOpenBlas = $env:OPENBLAS_NUM_THREADS
            $resPreviousMkl = $env:MKL_NUM_THREADS
            try {
                $env:OPENBLAS_NUM_THREADS = '1'
                $env:MKL_NUM_THREADS = '1'
                Invoke-Experiment @('rfread.resonator_reference_geometry')
                Invoke-Experiment @('rfread.resonator_reference', '--stage', 'freeze')
                Invoke-Experiment @('rfread.resonator_reference', '--stage', 'score')
                Invoke-Experiment @('rfread.audit_resonator_reference')
                Invoke-Experiment @('rfread.plot_resonator_reference')
            }
            finally {
                $env:OPENBLAS_NUM_THREADS = $resPreviousOpenBlas
                $env:MKL_NUM_THREADS = $resPreviousMkl
            }
        }
        if ($round -eq 31) {
            Invoke-Experiment @('rfread.empty_scene_calibration')
        }
        if ($round -eq 30) {
            Invoke-Experiment @('rfread.active_counterprobe')
        }
        if ($round -eq 29) {
            Invoke-Experiment @('rfread.residential_uwb_delay')
        }
        if ($round -eq 28) {
            Invoke-Experiment @('rfread.bistatic_wall_doppler')
        }
        if ($round -eq 27) {
            Invoke-Experiment @('rfread.operanet_bistatic_transfer')
        }
        if ($round -eq 26) {
            Invoke-Experiment @('rfread.operanet_bistatic_tags')
        }
        if ($round -eq 25) {
            Invoke-Experiment @('rfread.operanet_matched_routes')
        }
        if ($round -eq 24) {
            Invoke-Experiment @('rfread.operanet_direction_transfer')
        }
        if ($round -eq 23) {
            Invoke-Experiment @('rfread.operanet_walking_direction')
            Invoke-Experiment @('rfread.operanet_walking_direction', '--horizontal')
        }
        if ($round -eq 22) {
            if ($Recompute -or -not (Test-Path 'results\physical_cycles\22\policies.npz')) {
                Invoke-Experiment @('rfread.active_doppler', 'train')
            }
            Invoke-Experiment @('rfread.active_doppler', 'score')
            Invoke-Experiment @('rfread.plot_active_doppler')
        }
        if ($round -ge 6 -and $round -le 19) {
            $step = $widarSteps[$round]
            foreach ($cohort in $step.Cohorts) {
                if (-not $preparedCohorts[$cohort]) {
                    if ($Recompute -or -not (Test-Path -LiteralPath $widarFiles[$cohort] -PathType Leaf)) {
                        Invoke-Experiment @('rfread.widar_observations', '--cohort', $cohort)
                    }
                    $preparedCohorts[$cohort] = $true
                }
            }
            if ($round -eq 10 -and -not (Test-Path -LiteralPath 'results\physical_cycles\09\results.json' -PathType Leaf)) {
                Invoke-Experiment @('rfread.widar_shrinkage')
            }
            if ($round -eq 17 -and -not (Test-Path -LiteralPath 'results\physical_cycles\16\results.json' -PathType Leaf)) {
                Invoke-Experiment @('rfread.widar_joint_views')
            }
            if ($round -in 18,19 -and -not $drawRoomsReady) {
                $drawRoomOutputs = @('room1drawo_bridge.npz', 'room2drawo_bridge.npz', 'room3drawo.npz', 'observations_qa.json')
                $missing = $drawRoomOutputs | Where-Object { -not (Test-Path -LiteralPath (Join-Path 'results\physical_cycles\18' $_) -PathType Leaf) }
                if ($Recompute -or $missing) {
                    Invoke-Experiment @('rfread.widar_draw_rooms_observations')
                }
                $drawRoomsReady = $true
            }
            if ($round -eq 19) {
                if (-not (Test-Path -LiteralPath 'results\physical_cycles\18\results.json' -PathType Leaf)) {
                    Invoke-Experiment @('rfread.widar_draw_rooms')
                }
                $newOutputs = @('room3_repeat34.npz', 'observations_qa.json', 'room3_repeat34_audit.json')
                $missing = $newOutputs | Where-Object { -not (Test-Path -LiteralPath (Join-Path 'results\physical_cycles\19' $_) -PathType Leaf) }
                if ($Recompute -or $missing) {
                    Invoke-Experiment @('rfread.widar_draw_repeats_observations')
                }
            }
            Invoke-Experiment @($step.Module)
        }
    }
}
finally {
    Pop-Location
    $env:MKL_NUM_THREADS = $originalMklThreads
}
