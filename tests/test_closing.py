"""rl_hardware.closing: every step of a close runs, whatever fails or interrupts it."""

import threading

import pytest

from rl_hardware.closing import MAX_INTERRUPTS, acquire_within, run_all


def test_every_step_runs_in_order_after_one_fails():
    ran = []

    def fail():
        ran.append("fail")
        raise OSError("the bus broke")

    outcome = run_all([lambda: ran.append("a"), fail, lambda: ran.append("b")])
    assert ran == ["a", "fail", "b"]  # a failed step is not run again
    assert [str(error) for error in outcome.errors] == ["the bus broke"]
    assert outcome.interrupt is None


@pytest.mark.parametrize("kind", [KeyboardInterrupt, SystemExit])
def test_an_interrupted_step_runs_again_and_the_rest_follow(kind):
    ran = []
    interrupts = [kind("first"), kind("second")]

    def step():
        ran.append("step")
        if interrupts:
            raise interrupts.pop(0)

    outcome = run_all([step, lambda: ran.append("after")])
    assert ran == ["step", "step", "step", "after"]
    assert isinstance(outcome.interrupt, kind) and outcome.interrupt.args == ("first",)
    assert outcome.errors == []


def test_a_step_that_is_interrupted_for_ever_is_given_up_and_the_rest_still_run():
    ran = []

    def step():
        ran.append("step")
        raise KeyboardInterrupt

    outcome = run_all([step, lambda: ran.append("after")])
    assert ran == ["step"] * MAX_INTERRUPTS + ["after"]
    assert isinstance(outcome.interrupt, KeyboardInterrupt)


def test_the_interrupt_is_raised_before_an_error_which_rides_on_it():
    interrupts = [KeyboardInterrupt()]

    def interrupted():
        if interrupts:
            raise interrupts.pop()

    def fail():
        raise OSError("the bus broke")

    outcome = run_all([fail, interrupted])
    with pytest.raises(KeyboardInterrupt) as raised:
        outcome.raise_first()
    assert "the bus broke" in raised.value.__notes__[0]


def test_the_first_error_is_raised_with_the_rest_noted_and_a_clean_run_raises_nothing():
    def fail(text):
        raise OSError(text)

    with pytest.raises(OSError, match="one") as raised:
        run_all([lambda: fail("one"), lambda: fail("two")]).raise_first()
    assert "two" in raised.value.__notes__[0]
    run_all([lambda: None]).raise_first()


def free(lock):
    """Whether another thread can take ``lock``."""
    got = []

    def take():
        got.append(lock.acquire(timeout=0.2))
        if got[0]:
            lock.release()

    thread = threading.Thread(target=take)
    thread.start()
    thread.join()
    return got[0]


def test_a_lock_is_waited_for_no_longer_than_asked():
    lock = threading.RLock()
    holding, done = threading.Event(), threading.Event()

    def hold():
        with lock:
            holding.set()
            done.wait(5)

    holder = threading.Thread(target=hold)
    holder.start()
    assert holding.wait(5)
    assert acquire_within(lock, 0.01) is False
    done.set()
    holder.join()
    assert acquire_within(lock, 0.01) is True
    assert not free(lock)
    lock.release()


@pytest.mark.parametrize("taken", [True, False])
def test_an_interrupt_as_a_lock_is_taken_does_not_leave_it_held(taken):
    """Python delivers a signal between the acquire and the caller's ``try``."""
    lock = threading.RLock()

    class Interrupted:
        release = staticmethod(lock.release)

        @staticmethod
        def acquire(timeout):
            if taken:
                lock.acquire(timeout=timeout)
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        acquire_within(Interrupted(), 0.01)
    assert free(lock)
