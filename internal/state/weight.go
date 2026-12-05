package state

const (
	DefaultWeight = 50
	MaxWeight     = 100
)

func cloneWeight(weight *int) *int {
	if weight == nil {
		return nil
	}
	cloned := *weight
	return &cloned
}
