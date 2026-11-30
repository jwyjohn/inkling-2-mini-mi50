package kfd

import (
	"fmt"
	"time"
	"unsafe"
)

// linux/kfd_ioctl.h. Signal events use an eight-byte mailbox per slot.
const eventSlots = 4096

type createEventArgs struct {
	PageOffset                               uint64
	Trigger, Type, AutoReset, Node, ID, Slot uint32
}

type eventID struct{ ID, Pad uint32 }

type eventData struct {
	Payload   [32]byte // union of signal, memory and hardware event data
	Extension uint64
	ID, Pad   uint32
}

type waitEventsArgs struct {
	Events                        uint64
	Count, All, TimeoutMS, Result uint32
}

var (
	iocCreateEvent  = ioc(iocRead|iocWrite, 0x08, unsafe.Sizeof(createEventArgs{}))
	iocDestroyEvent = ioc(iocWrite, 0x09, unsafe.Sizeof(eventID{}))
	iocWaitEvents   = ioc(iocRead|iocWrite, 0x0c, unsafe.Sizeof(waitEventsArgs{}))
)

type completionEvent struct {
	signal *Signal
	data   eventData
}

// EventSignal returns a dedicated completion signal for this queue. The MI50
// command processor writes the mailbox and interrupts KFD on completion.
// Ordinary signals from the queue's rotating pool retain their polling path.
func (q *Queue) EventSignal() (*Signal, error) {
	d := q.dev
	d.eventMu.Lock()
	defer d.eventMu.Unlock()
	if q.event != nil {
		return q.event.signal, nil
	}
	args := createEventArgs{AutoReset: 1}
	page := d.eventPage
	if page == nil {
		var err error
		page, err = d.Alloc(eventSlots*8, GTT)
		if err != nil {
			return nil, err
		}
		args.PageOffset = page.handle
	}
	if err := ioctl(d.kfd, iocCreateEvent, unsafe.Pointer(&args)); err != nil {
		return nil, err
	}
	d.eventPage = page
	event := &completionEvent{data: eventData{ID: args.ID}}
	if args.Slot >= eventSlots {
		event.destroy(d.kfd)
		return nil, fmt.Errorf("KFD returned invalid event slot %d", args.Slot)
	}
	storage, err := d.Alloc(signalBytes, GTT)
	if err != nil {
		event.destroy(d.kfd)
		return nil, err
	}
	// amd_signal_t starts with kind, value, event_mailbox_ptr and event_id.
	p := storage.Ptr()
	clear(storage.Bytes()[:signalBytes])
	*(*int64)(p) = signalKindUser
	*(*uint64)(unsafe.Add(p, 16)) = page.VA + uint64(args.Slot)*8
	*(*uint32)(unsafe.Add(p, 24)) = args.ID
	event.signal = &Signal{VA: storage.VA, value: (*int64)(unsafe.Add(p, 8))}
	event.signal.Reset()
	q.event = event
	return event.signal, nil
}

func (e *completionEvent) destroy(fd int) error {
	args := eventID{ID: e.data.ID}
	return ioctl(fd, iocDestroyEvent, unsafe.Pointer(&args))
}

func (e *completionEvent) wait(fd int, timeout time.Duration) error {
	deadline := time.Now().Add(timeout)
	// An auto-reset notification may be pending from a previous operation
	// that finished before the host slept. Only the AQL value proves completion.
	for !e.signal.Done() {
		left := time.Until(deadline)
		if left <= 0 {
			return fmt.Errorf("GPU completion event %d timed out after %v", e.data.ID, timeout)
		}
		args := waitEventsArgs{Events: uint64(uintptr(unsafe.Pointer(&e.data))), Count: 1,
			TimeoutMS: uint32((left + time.Millisecond - 1) / time.Millisecond)}
		if err := ioctl(fd, iocWaitEvents, unsafe.Pointer(&args)); err != nil {
			return fmt.Errorf("wait for GPU completion event: %w", err)
		}
		if args.Result > 1 {
			return fmt.Errorf("KFD wait for event %d returned %d", e.data.ID, args.Result)
		}
	}
	return nil
}
