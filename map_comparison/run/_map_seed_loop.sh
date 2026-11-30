# Shared seed loop for the MAP launchers. Source it from a launcher, then call
# run_map_seeds <experiment> <method> <config> <banner> "$@".
#
# SEED and SEED_COUNT mirror BayOpt's run_scripts so one sweep can be launched
# the same way on both sides: SEED=42 SEED_COUNT=10 runs seeds 42..51. Passing
# an explicit --seed in the forwarded arguments overrides both and runs only
# that seed. Each seed writes its own log so concurrent seeds stay readable.

run_map_seeds() {
    local experiment="$1" method="$2" config="$3" banner="$4"
    shift 4

    local explicit_seed=""
    local index
    for ((index = 1; index <= $#; index += 1)); do
        if [[ "${!index}" == "--seed" ]]; then
            local next=$((index + 1))
            explicit_seed="${!next:-}"
        elif [[ "${!index}" == --seed=* ]]; then
            explicit_seed="${!index#--seed=}"
        fi
    done

    local seed_start seed_count
    if [[ -n "${explicit_seed}" ]]; then
        seed_start="${explicit_seed}"
        seed_count=1
    else
        seed_start="${SEED:-42}"
        seed_count="${SEED_COUNT:-1}"
    fi

    if ! [[ "${seed_start}" =~ ^-?[0-9]+$ ]]; then
        echo "SEED must be an integer, got: ${seed_start}" >&2
        return 1
    fi
    if ! [[ "${seed_count}" =~ ^[0-9]+$ ]] || ((seed_count <= 0)); then
        echo "SEED_COUNT must be a positive integer, got: ${seed_count}" >&2
        return 1
    fi

    mkdir -p logs/map_llm

    local offset current_seed log_file
    for ((offset = 0; offset < seed_count; offset += 1)); do
        current_seed=$((seed_start + offset))
        log_file="logs/map_llm/${experiment}_${method}_s${current_seed}.log"
        {
            printf '\n[%s] %s (seed %s)\n' "$(date -u +%FT%TZ)" "${banner}" "${current_seed}"
            if [[ -n "${explicit_seed}" ]]; then
                python -u run_map_llm.py --config "${config}" --method "${method}" "$@"
            else
                python -u run_map_llm.py \
                    --config "${config}" \
                    --method "${method}" \
                    --seed "${current_seed}" \
                    "$@"
            fi
        } 2>&1 | tee -a "${log_file}"
    done
}
